"""Isolated 2D/official-4D x FP32/official-BF16 NorMuon comparison.

The 4D branch calls the retained official SingleDeviceNorMuon.step directly.
Hooks only record diagnostics or replace the NS dtype for the FP32 control.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

PLAN = Path(__file__).resolve().parent
CODE = PLAN.parent
sys.path.insert(0, str(CODE))

import torch
import train
import optim.optimizers as adapted
from optim.polar import polar as fp32_polar

BaseOptimizer = adapted.MatrixOptimizer
GROUPS = {
    'normuon': ('channel_2d', 'float32'),
    'normuon_2d_bf16': ('channel_2d', 'bfloat16'),
    'normuon_official4d_fp32': ('official_4d', 'float32'),
    'normuon_official4d_bf16': ('official_4d', 'bfloat16'),
}


def load_official():
    spec = importlib.util.spec_from_file_location('frozen_official_normuon', CODE / 'normuon.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ComparisonOptimizer(BaseOptimizer):
    def __init__(self, named_params, **kwargs):
        variant = kwargs.pop('variant', 'normuon')
        self.layout, self.polar_dtype = GROUPS[variant]
        if kwargs.get('method', 'jordan') != 'jordan' or kwargs.get('steps', 5) != 5:
            raise ValueError('This comparison fixes Jordan K=5')
        super().__init__(named_params, variant='normuon', **kwargs)
        self.source = load_official()
        self.source_ns = self.source.zeropower_via_newtonschulz5
        self.source_update = self.source.normuon_update
        self.records = []
        self.active = None
        self.next_parameter = 0
        if self.layout == 'official_4d':
            # Keep actual official parameter/state shapes and official step code.
            for group in self.param_groups:
                group['momentum'] = group['beta1']
            self.source.zeropower_via_newtonschulz5 = self._polar
            self.source.normuon_update = self._update
        else:
            # Only the polar dtype changes; row EMA and weights remain FP32.
            adapted.polar = self._polar_2d

    def _polar_2d(self, z, method='jordan', steps=5, coefficients=None, eps_norm=1e-7):
        if self.polar_dtype == 'bfloat16':
            return self.source_ns(z, steps=steps).to(z.dtype)
        return fp32_polar(z, method=method, steps=steps, coefficients=coefficients, eps_norm=eps_norm)

    def _polar(self, z, steps=5):
        if self.capture or self.capture_z_only:
            self.active['Z'] = z.detach().clone()
        o = (self.source_ns(z, steps=steps) if self.polar_dtype == 'bfloat16'
             else fp32_polar(z, method='jordan', steps=steps))
        if self.capture:
            # The original code casts O back to gradient dtype before normalizing.
            self.active['O'] = o.to(self.active_dtype).detach().clone()
        return o

    def _update(self, grad, momentum, second_momentum, **kwargs):
        name, parameter = self.records[self.next_parameter]
        self.next_parameter += 1
        self.active_dtype = grad.dtype
        self.active = {}
        if self.capture:
            # Official grad.lerp_ mutates grad: preserve the true G beforehand.
            self.active['W'] = parameter.detach().reshape(parameter.shape[0], -1).clone()
            self.active['G'] = grad.detach().reshape(grad.shape[0], -1).clone()
        direction = self.source_update(grad, momentum, second_momentum, **kwargs)
        if self.capture:
            self.active.update(
                M=momentum.detach().reshape(momentum.shape[0], -1).clone(),
                D=direction.detach().reshape(direction.shape[0], -1).clone(),
                v=second_momentum.detach().clone(),
            )
        if self.capture or self.capture_z_only:
            self.last_diagnostics[name] = self.active
        return direction

    def step(self, closure=None):
        if self.layout == 'channel_2d':
            # Set for this instance in case a small check uses multiple optimizers.
            adapted.polar = self._polar_2d
            return super().step(closure)
        self.records = [(name, p) for group in self.param_groups
                        for name, p in zip(group['param_names'], group['params'])]
        self.next_parameter = 0
        self.last_diagnostics = {}
        return self.source.SingleDeviceNorMuon.step(self, closure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = train.Config(**json.loads(args.config.read_text()))
    run_comparison(cfg)


def run_comparison(cfg):
    layout, dtype = GROUPS[cfg.variant]
    train.MatrixOptimizer = ComparisonOptimizer
    result = train.run(cfg)
    provenance = {
        'layout': layout, 'polar_dtype': dtype, 'model_and_state_dtype': 'float32',
        'official_source': str(CODE / 'normuon.py'),
        'comparison_script': str(Path(__file__).resolve()),
        'original_single_device_step_called': layout == 'official_4d',
        'test_set_used': False,
    }
    train.write_json(Path(cfg.output) / 'comparison.json', provenance)
    result['comparison'] = provenance
    train.write_json(Path(cfg.output) / 'summary.json', result)


if __name__ == '__main__':
    main()
