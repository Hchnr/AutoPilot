"""Explicit, journaled stages for Kubernetes replica changes."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from autopilot.integrations import kubernetes as k
from autopilot.reconciler.executor import _locked


def _event(journal: dict, status: str) -> None:
    journal['status'] = status
    journal['events'].append({'status': status, 'at': datetime.now(UTC).isoformat()})


def _ready(deployment: dict, journal: dict) -> bool:
    replicas, generation, _, observed, ready, available, updated = k._observed(journal, deployment)
    return observed is not None and observed >= generation and ready == available == updated == replicas


def _state(deployment: dict, journal: dict) -> tuple[int, int, str, object]:
    replicas, generation, version, *_ = k._observed(journal, deployment)
    return replicas, generation, version, k._annotations(deployment).get(k._OPERATION_ANNOTATION)


def _wait(journal: dict, path: Path, deployment: dict, *, binary: str, timeout: float, rollback: bool = False) -> dict:
    deadline = time.monotonic() + timeout
    target = journal['original_replicas'] if rollback else journal['stage']['to']
    generation = journal['rollback_generation'] if rollback else journal['stage']['generation'] + 1
    marker = journal['operation_id'] + (':rollback' if rollback else '')
    while True:
        replicas, actual_generation, _, actual_marker = _state(deployment, journal)
        if (replicas, actual_generation, actual_marker) != (target, generation, marker):
            raise k.KubernetesError('Deployment changed during rollout; refusing further changes')
        k._journal_status(journal, deployment)
        if _ready(deployment, journal):
            if rollback:
                if journal['status'] != 'rolled_back':
                    _event(journal, 'rolled_back')
            elif journal['stage_index'] + 1 == len(journal['stage_targets']):
                journal['applied_generation'] = generation
                if journal['status'] != 'ready':
                    _event(journal, 'ready')
            elif journal['status'] != 'stage_ready':
                _event(journal, 'stage_ready')
            k._save_journal(path, journal)
            return journal
        conditions = deployment.get('status', {}).get('conditions', [])
        if not rollback and isinstance(conditions, list) and any(
            isinstance(c, dict) and c.get('type') == 'Progressing' and c.get('status') == 'False'
            and c.get('reason') == 'ProgressDeadlineExceeded' for c in conditions
        ):
            if journal['status'] != 'failed':
                _event(journal, 'failed')
            k._save_journal(path, journal)
            return journal
        if time.monotonic() >= deadline:
            k._save_journal(path, journal)
            return journal
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
        deployment = k.read_deployment(journal['deployment'], journal['namespace'], context=journal['context'], binary=binary)


def apply_staged(plan_path: str | Path, actions_path: str | Path, *, name: str, namespace: str,
                 journal_path: str | Path, steps: int, context: str | None = None,
                 binary: str = 'kubectl', timeout_seconds: float = 0) -> dict:
    """Perform at most one replica mutation; an explicit retry advances a ready stage."""
    if type(steps) is not int or not 2 <= steps <= 1000:
        raise k.KubernetesError('staged rollout steps must be between 2 and 1000')
    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise k.KubernetesError('timeout_seconds must be finite and non-negative')
    path = Path(journal_path).resolve()
    if path in {Path(plan_path).resolve(), Path(actions_path).resolve()}:
        raise k.KubernetesError('operation journal must not overwrite the plan or actions')
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(path):
            plan_rev = sha256(Path(plan_path).read_bytes()).hexdigest()
            action_rev = sha256(Path(actions_path).read_bytes()).hexdigest()
            deployment = k.read_deployment(name, namespace, context=context, binary=binary)
            if path.exists():
                journal = k._load_journal(path)
                if (journal.get('operation_kind'), journal.get('plan_revision'), journal.get('action_revision'),
                    journal.get('deployment'), journal.get('namespace'), journal.get('context'), journal.get('steps')) != (
                    'staged', plan_rev, action_rev, name, namespace, context, steps):
                    raise k.KubernetesError('journal does not match the staged plan, actions or target')
                if journal['status'] in ('rolling_back', 'rolled_back', 'failed'):
                    raise k.KubernetesError('operation failed or is being rolled back; inspect or roll back')
            else:
                preview = k.preview_scale(plan_path, actions_path, deployment, name=name, namespace=namespace)
                if 'replicas' not in deployment['spec']:
                    raise k.KubernetesError('Deployment must explicitly declare spec.replicas for compare-and-swap')
                original, target = preview['desired_replicas'], preview['target_replicas']
                distance = abs(target - original)
                if distance < 2:
                    raise k.KubernetesError('staged rollout requires a change of at least two replicas')
                count = min(steps, distance)
                direction = 1 if target > original else -1
                targets = [original + direction * ((distance * i + count - 1) // count) for i in range(1, count + 1)]
                journal = {'schema_version': 1, 'operation_kind': 'staged', 'operation_id': uuid4().hex,
                           'deployment': name, 'namespace': namespace, 'context': context, 'uid': preview['uid'],
                           'initial_resource_version': preview['resource_version'], 'initial_generation': preview['generation'],
                           'original_replicas': original, 'target_replicas': target, 'plan_revision': plan_rev,
                           'action_revision': action_rev, 'steps': steps, 'stage_targets': targets, 'stage_index': 0,
                           'stage': {'from': original, 'to': targets[0], 'generation': preview['generation'],
                                     'resource_version': preview['resource_version'],
                                     'marker': k._annotations(deployment).get(k._OPERATION_ANNOTATION)}, 'events': []}
                _event(journal, 'stage_prepared')
                k._save_journal(path, journal)
            if journal['status'] == 'ready':
                return _wait(journal, path, deployment, binary=binary, timeout=timeout_seconds)
            if journal['status'] == 'stage_ready':
                replicas, generation, version, marker = _state(deployment, journal)
                stage = journal['stage']
                if (replicas, generation, marker) != (stage['to'], stage['generation'] + 1, journal['operation_id']) or not _ready(deployment, journal):
                    raise k.KubernetesError('previous rollout stage is no longer ready or has changed')
                journal['stage_index'] += 1
                journal['stage'] = {'from': replicas, 'to': journal['stage_targets'][journal['stage_index']],
                                    'generation': generation, 'resource_version': version, 'marker': marker}
                _event(journal, 'stage_prepared')
                k._save_journal(path, journal)
            stage = journal['stage']
            replicas, generation, version, marker = _state(deployment, journal)
            if journal['status'] == 'stage_prepared' and (replicas, generation, version, marker) == (
                stage['from'], stage['generation'], stage['resource_version'], stage['marker']):
                if sha256(Path(plan_path).read_bytes()).hexdigest() != plan_rev or sha256(Path(actions_path).read_bytes()).hexdigest() != action_rev:
                    raise k.KubernetesError('plan or actions changed before applying')
                patch = k._scale_patch(deployment, stage['to'], journal['operation_id'])
                k._require_exclusive_scaling(name, namespace, context=context, binary=binary)
                k._run_patch(name, namespace, context, binary, patch)
                deployment = k.read_deployment(name, namespace, context=context, binary=binary)
            replicas, generation, _, marker = _state(deployment, journal)
            if (replicas, generation, marker) != (stage['to'], stage['generation'] + 1, journal['operation_id']):
                raise k.KubernetesError('Deployment changed before rollout stage; refusing further changes')
            if journal['status'] == 'stage_prepared':
                _event(journal, 'stage_submitted')
                k._save_journal(path, journal)
            return _wait(journal, path, deployment, binary=binary, timeout=timeout_seconds)
    except (OSError, KeyError, TypeError) as exc:
        raise k.KubernetesError(f'could not use staged operation journal: {exc}') from exc


def rollback_staged(journal_path: str | Path, *, binary: str = 'kubectl', timeout_seconds: float = 0) -> dict:
    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise k.KubernetesError('timeout_seconds must be finite and non-negative')
    path = Path(journal_path).resolve()
    try:
        with _locked(path):
            journal = k._load_journal(path)
            if journal.get('operation_kind') != 'staged':
                raise k.KubernetesError('journal is not a staged operation')
            name, namespace, context = journal['deployment'], journal['namespace'], journal['context']
            deployment = k.read_deployment(name, namespace, context=context, binary=binary)
            replicas, generation, version, marker = _state(deployment, journal)
            stage, op_id, original = journal['stage'], journal['operation_id'], journal['original_replicas']
            if journal['status'] == 'rolled_back' and journal['events'][-1]['status'] == 'cancelled':
                if (replicas, generation, version, marker) != (stage['from'], stage['generation'], stage['resource_version'], stage['marker']):
                    raise k.KubernetesError('Deployment changed after cancellation')
                return journal
            if journal['status'] == 'stage_prepared' and journal['stage_index'] == 0 and (replicas, generation, version, marker) == (stage['from'], stage['generation'], stage['resource_version'], stage['marker']):
                _event(journal, 'cancelled')
                journal['status'] = 'rolled_back'
                k._save_journal(path, journal)
                return journal
            if journal['status'] not in ('rolling_back', 'rolled_back'):
                candidates = {(stage['to'], stage['generation'] + 1, op_id)}
                if journal['status'] == 'stage_prepared' and journal['stage_index'] > 0:
                    candidates.add((stage['from'], stage['generation'], op_id))
                if (replicas, generation, marker) not in candidates:
                    raise k.KubernetesError('Deployment changed; refusing rollback')
                journal['rollback_from'] = replicas
                journal['rollback_generation'] = generation + 1
                _event(journal, 'rolling_back')
                k._save_journal(path, journal)
            if (replicas, generation, marker) == (journal['rollback_from'], journal['rollback_generation'] - 1, op_id):
                patch = k._scale_patch(deployment, original, op_id + ':rollback')
                patch.insert(3, {'op': 'test', 'path': k._OPERATION_PATH, 'value': op_id})
                patch.insert(3, {'op': 'test', 'path': '/metadata/generation', 'value': generation})
                k._require_exclusive_scaling(name, namespace, context=context, binary=binary)
                k._run_patch(name, namespace, context, binary, patch)
                deployment = k.read_deployment(name, namespace, context=context, binary=binary)
            return _wait(journal, path, deployment, binary=binary, timeout=timeout_seconds, rollback=True)
    except (OSError, KeyError, TypeError) as exc:
        raise k.KubernetesError(f'could not use staged operation journal: {exc}') from exc
