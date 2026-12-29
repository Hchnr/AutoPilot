"""Staged rollouts progress only after observed readiness and explicit retries."""

import json

import pytest

from autopilot.integrations import kubernetes
from autopilot.integrations.kubernetes_sync import sync_plan
from tests.test_kubernetes_apply import FakeDeployment
from tests.test_kubernetes_preview import _artifacts


@pytest.fixture
def cluster(monkeypatch):
    fake = FakeDeployment()
    monkeypatch.setattr(kubernetes, 'read_deployment', fake.read)
    monkeypatch.setattr(kubernetes, '_run_patch', fake.patch)
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', lambda *args, **kwargs: None)
    return fake


def setup_rollout(tmp_path):
    plan, actions = _artifacts(tmp_path)
    data = json.loads(actions.read_text())
    data[0]['to_value'] = 4
    actions.write_text(json.dumps(data))
    return plan, actions, tmp_path / 'op.json'


def apply(plan, actions, journal, **kwargs):
    return kubernetes.apply_scale(plan, actions, name='model', namespace='inference',
                                  journal_path=journal, steps=2, **kwargs)


def test_rollout_waits_then_advances_once_and_syncs(tmp_path, cluster):
    plan, actions, journal = setup_rollout(tmp_path)
    assert apply(plan, actions, journal)['status'] == 'stage_submitted'
    assert apply(plan, actions, journal)['status'] == 'stage_submitted'
    assert len(cluster.calls) == 1
    cluster.ready()
    assert apply(plan, actions, journal)['status'] == 'stage_ready'
    assert len(cluster.calls) == 1
    with pytest.raises(kubernetes.KubernetesError, match='requires a ready'):
        sync_plan(journal, plan)
    assert apply(plan, actions, journal)['status'] == 'stage_submitted'
    assert cluster.doc['spec']['replicas'] == 4
    assert len(cluster.calls) == 2
    cluster.ready()
    assert apply(plan, actions, journal)['status'] == 'ready'
    assert sync_plan(journal, plan)['replicas'] == 4
    assert len(cluster.calls) == 2


def test_ambiguous_stage_write_and_rollback_are_recovered(tmp_path, cluster):
    plan, actions, journal = setup_rollout(tmp_path)
    cluster.fail_after_write = True
    with pytest.raises(kubernetes.KubernetesError, match='interrupted'):
        apply(plan, actions, journal)
    cluster.ready()
    assert apply(plan, actions, journal)['status'] == 'stage_ready'
    assert len(cluster.calls) == 1
    cluster.fail_after_write = True
    with pytest.raises(kubernetes.KubernetesError, match='interrupted'):
        kubernetes.rollback_scale(journal)
    cluster.ready()
    assert kubernetes.rollback_scale(journal)['status'] == 'rolled_back'
    assert len(cluster.calls) == 2
    assert sync_plan(journal, plan)['replicas'] == 2


def test_external_change_and_controller_block_next_stage(tmp_path, cluster, monkeypatch):
    plan, actions, journal = setup_rollout(tmp_path)
    apply(plan, actions, journal)
    cluster.ready()
    assert apply(plan, actions, journal)['status'] == 'stage_ready'
    cluster.doc['status']['readyReplicas'] = 2
    with pytest.raises(kubernetes.KubernetesError, match='no longer ready'):
        apply(plan, actions, journal)
    cluster.ready()
    def conflict(*args, **kwargs):
        raise kubernetes.KubernetesError('competing controller')
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', conflict)
    with pytest.raises(kubernetes.KubernetesError, match='competing controller'):
        apply(plan, actions, journal)
    assert len(cluster.calls) == 1
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', lambda *args, **kwargs: None)
    cluster.doc['metadata']['generation'] += 1
    with pytest.raises(kubernetes.KubernetesError, match='changed'):
        apply(plan, actions, journal)
    with pytest.raises(kubernetes.KubernetesError, match='changed'):
        kubernetes.rollback_scale(journal)


def test_staged_journal_cannot_be_used_as_single_step(tmp_path, cluster):
    plan, actions, journal = setup_rollout(tmp_path)
    apply(plan, actions, journal)
    with pytest.raises(kubernetes.KubernetesError, match='staged journal'):
        kubernetes.apply_scale(plan, actions, name='model', namespace='inference', journal_path=journal)


def test_rollback_after_next_stage_blocked_and_cancel_before_first_write(tmp_path, cluster, monkeypatch):
    plan, actions, journal = setup_rollout(tmp_path)
    def conflict(*args, **kwargs):
        raise kubernetes.KubernetesError('controller conflict')
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', conflict)
    with pytest.raises(kubernetes.KubernetesError, match='controller conflict'):
        apply(plan, actions, journal)
    assert kubernetes.rollback_scale(journal)['events'][-1]['status'] == 'cancelled'
    assert kubernetes.rollback_scale(journal)['status'] == 'rolled_back'
    journal.unlink()
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', lambda *args, **kwargs: None)
    apply(plan, actions, journal)
    cluster.ready()
    apply(plan, actions, journal)
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', conflict)
    with pytest.raises(kubernetes.KubernetesError, match='controller conflict'):
        apply(plan, actions, journal)
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', lambda *args, **kwargs: None)
    assert kubernetes.rollback_scale(journal)['status'] == 'rolling_back'
    cluster.ready()
    assert kubernetes.rollback_scale(journal)['status'] == 'rolled_back'
    assert sync_plan(journal, plan)['replicas'] == 2


def test_cli_retries_ready_stage_then_rolls_back_final_target(tmp_path, cluster):
    from click.testing import CliRunner

    from autopilot.cli import main

    plan, actions, journal = setup_rollout(tmp_path)
    command = ['kubernetes-apply', '--plan', str(plan), '--actions', str(actions),
               '--deployment', 'model', '--namespace', 'inference', '--journal', str(journal),
               '--steps', '2']
    runner = CliRunner()
    assert json.loads(runner.invoke(main, command).output)['status'] == 'stage_submitted'
    cluster.ready()
    assert json.loads(runner.invoke(main, command).output)['status'] == 'stage_ready'
    cluster.fail_after_write = True
    assert runner.invoke(main, command).exit_code != 0
    cluster.ready()
    assert json.loads(runner.invoke(main, command).output)['status'] == 'ready'
    assert len(cluster.calls) == 2
    assert kubernetes.rollback_scale(journal)['status'] == 'rolling_back'
    cluster.ready()
    assert kubernetes.rollback_scale(journal)['status'] == 'rolled_back'
    assert sync_plan(journal, plan)['replicas'] == 2


def test_stage_requires_current_generation_and_updated_replicas(tmp_path, cluster):
    plan, actions, journal = setup_rollout(tmp_path)
    apply(plan, actions, journal)
    cluster.ready()
    cluster.doc['status']['observedGeneration'] -= 1
    assert apply(plan, actions, journal)['status'] == 'stage_submitted'
    cluster.ready()
    cluster.doc['status']['updatedReplicas'] -= 1
    assert apply(plan, actions, journal)['status'] == 'stage_submitted'
    assert len(cluster.calls) == 1
    cluster.ready()
    assert apply(plan, actions, journal)['status'] == 'stage_ready'
    cluster.doc['metadata']['generation'] += 1
    with pytest.raises(kubernetes.KubernetesError, match='no longer ready or has changed'):
        apply(plan, actions, journal)
    assert len(cluster.calls) == 1


def test_new_controller_refuses_rollback(tmp_path, cluster, monkeypatch):
    plan, actions, journal = setup_rollout(tmp_path)
    apply(plan, actions, journal)
    def conflict(*args, **kwargs):
        raise kubernetes.KubernetesError('HPA controller conflict')
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', conflict)
    with pytest.raises(kubernetes.KubernetesError, match='HPA controller conflict'):
        kubernetes.rollback_scale(journal)
    assert len(cluster.calls) == 1
    assert cluster.doc['spec']['replicas'] == 3
    monkeypatch.setattr(kubernetes, '_require_exclusive_scaling', lambda *args, **kwargs: None)
    assert kubernetes.rollback_scale(journal)['status'] == 'rolling_back'
