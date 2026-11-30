"""Optional frozen ACT batching with independent native temporal-ensemble histories.

Not connected to the running trainer. Batch-size-dependent numerical differences
must be measured before adopting this adapter in an experiment.
"""
import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from learning.residual_task import FrozenACT


class IndependentEnsembles:
    """Reuse LeRobot's algorithm verbatim; reset only the requested environment."""

    def __init__(self, environments, coefficient=0.01, chunk_size=100):
        if environments < 1:
            raise ValueError('At least one environment required')
        self.histories = [ACTTemporalEnsembler(coefficient, chunk_size)
                          for _ in range(environments)]

    def reset(self, environment_ids):
        if any(index < 0 or index >= len(self.histories) for index in environment_ids):
            raise ValueError('Environment ID outside configured range')
        for index in environment_ids:
            self.histories[index].reset()

    def update(self, chunks, environment_ids):
        if len(environment_ids) != len(chunks) or len(set(environment_ids)) != len(environment_ids):
            raise ValueError('One unique environment ID required per chunk')
        if any(index < 0 or index >= len(self.histories) for index in environment_ids):
            raise ValueError('Environment ID outside configured range')
        return torch.cat([self.histories[index].update(chunks[i:i+1])
                          for i, index in enumerate(environment_ids)], dim=0)


class BatchedFrozenACT:
    """One model, native preprocessing/postprocessing, one TE history per world."""

    def __init__(self, checkpoint, environments, device='cuda', amp=True):
        self.base = FrozenACT(checkpoint, device)
        self.ensembles = IndependentEnsembles(environments)
        self.amp = amp

    def reset(self, environment_ids):
        self.ensembles.reset(environment_ids)

    def action(self, observations, tasks, environment_ids):
        if len(observations) != len(tasks) or len(observations) != len(environment_ids):
            raise ValueError('Observations, tasks and IDs must have equal lengths')
        batch = self.base.convert({
            'agent_pos': np.stack([o['agent_pos'] for o in observations]),
            'pixels': {key: np.stack([o['pixels'][key] for o in observations])
                       for key in observations[0]['pixels']},
        })
        batch['task'] = tasks
        with torch.inference_mode(), torch.autocast(
            device_type=self.base.device.split(':')[0], dtype=torch.float16,
            enabled=self.amp and self.base.device.startswith('cuda'),
        ):
            chunks = self.base.policy.predict_action_chunk(self.base.pre(batch))
            native = self.base.post(self.ensembles.update(chunks, environment_ids))
        return native.detach().cpu().numpy().astype(np.float32)
