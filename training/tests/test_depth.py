"""Depth distillation's arithmetic. No download, no GPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cgtrain import depth  # noqa: E402

MASK = torch.tensor([[True, True, True], [True, True, False]])


def test_the_loss_is_dorys_policy_gradient_averaged_over_every_option():
    torch.manual_seed(0)
    deeper, start = torch.randn(2, 3), torch.randn(2, 3)
    ours = start.clone().requires_grad_()
    depth.depth_loss(deeper, ours, MASK).backward()

    logits = start.clone().requires_grad_()
    log_p = logits.masked_fill(~MASK, -1e4).log_softmax(-1)
    advantage = (deeper.masked_fill(~MASK, -1e4).log_softmax(-1) - log_p).detach()
    # The expected REINFORCE step: every option, weighted by its probability.
    expected_reward = (log_p.detach().exp() * advantage * log_p * MASK).sum(-1).mean()
    (-expected_reward).backward()
    assert torch.allclose(ours.grad, logits.grad, atol=1e-6)


def test_equal_answers_cost_nothing_and_the_deeper_answer_is_fixed():
    logits = torch.randn(2, 3, requires_grad=True)
    deeper = logits.detach().clone().requires_grad_()
    loss = depth.depth_loss(deeper, logits, MASK)
    loss.backward()
    assert loss.item() == pytest.approx(0, abs=1e-6)
    assert deeper.grad is None


@pytest.mark.parametrize(("loops", "teacher"), [(1, "student"), (2, "frozen")])
def test_only_full_depth_teaches_from_the_frozen_copy(loops, teacher):
    asked = []

    def model(name):
        return lambda _inputs, k: (asked.append((name, k)), None)

    depth.deeper_answer(model("student"), model("frozen"), [], loops, 3)
    assert asked == [(teacher, loops + 1)]


def test_the_gap_is_positive_when_more_loops_are_better():
    def entry(loss, kl):
        return {"val_loss": loss, "teacher_agreement": {"mean_kl": kl}}

    assert depth.gaps({1: entry(0.9, 0.5), 2: entry(0.8, 0.4), 3: entry(0.7, 0.2)}) == {
        "val_loss": 0.2, "teacher_kl": 0.3}
