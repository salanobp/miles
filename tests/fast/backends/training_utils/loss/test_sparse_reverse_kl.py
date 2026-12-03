"""``top512_special_tail_reverse_kl`` against an independent float64 reference.

The reference never sees a compact row: it groups the full student and teacher distributions into explicitly
disjoint classes (each teacher Top-64 ID, each special ID outside it, every other ID in the tail) and sums the
probabilities of every class, the tail included.
"""

import torch

from miles.backends.training_utils.loss.hub.sparse_reverse_kl import top512_special_tail_reverse_kl

VOCAB = 248320  # Qwen3.5's, so the real special IDs exist
TOP = 64
SPECIAL_IDS = range(248044, 248077)  # the teacher's wire contract, fixed apart from the loss's own constant


def _logits() -> tuple[torch.Tensor, torch.Tensor]:
    """float64 student and teacher logits, one row per case."""
    g = torch.Generator().manual_seed(0)
    student = 2 * torch.randn(4, VOCAB, generator=g, dtype=torch.float64)
    teacher = 2 * torch.randn(4, VOCAB, generator=g, dtype=torch.float64)
    # 0: five specials inside the teacher's Top-64, the other 28 outside it
    teacher[0, list(SPECIAL_IDS)[:5]] += 20
    # 1: the student ranks first 100 tokens from the teacher's tail
    student[1, teacher[1].argsort()[:100]] += 12
    # 2: a tiny positive tail for both: every ID but 64 head IDs sits 45 (student) or 50 (teacher) below the head
    head = torch.randperm(VOCAB, generator=g)[:TOP]
    student[2], teacher[2] = -45.0, -50.0
    student[2, head] = torch.randn(TOP, generator=g, dtype=torch.float64)
    teacher[2, head] = torch.randn(TOP, generator=g, dtype=torch.float64)
    # 3: the student is a sharpened teacher, where KL(S||T) and KL(T||S) differ
    student[3] = 3 * teacher[3]
    return student, teacher


def _teacher_rows(teacher: torch.Tensor, top: int = TOP) -> tuple[torch.Tensor, ...]:
    """The compact rows: int32 Top-``top`` IDs and float32 logprobs, special logprobs and the logprob of the rest."""
    logprobs = teacher.log_softmax(-1)
    top_logprobs, top_ids = logprobs.topk(top)
    rest = logprobs.exp().scatter(-1, top_ids, 0)
    rest[:, list(SPECIAL_IDS)] = 0
    return top_ids.int(), top_logprobs.float(), logprobs[:, list(SPECIAL_IDS)].float(), rest.sum(-1).log().float()


def _reference_kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    kls = []
    for s_row, t_row in zip(student.log_softmax(-1), teacher.log_softmax(-1), strict=True):
        classes = torch.full((VOCAB,), -1)
        classes[t_row.topk(TOP).indices] = torch.arange(TOP)
        outside = [s for s in SPECIAL_IDS if classes[s] < 0]
        classes[outside] = TOP + torch.arange(len(outside))
        classes[classes < 0] = TOP + len(outside)
        p_s = torch.zeros(TOP + len(outside) + 1, dtype=torch.float64).scatter_add(0, classes, s_row.exp())
        p_t = torch.zeros(TOP + len(outside) + 1, dtype=torch.float64).scatter_add(0, classes, t_row.exp())
        kls.append((p_s * (p_s.log() - p_t.log())).sum())
    return torch.stack(kls)


def test_matches_float64_reference_in_value_and_gradient():
    student, teacher = _logits()
    rows = _teacher_rows(teacher)
    # the cases hold: specials on both sides of the Top-64 in row 0, a tiny student tail in row 2
    top_ids = rows[0].long()
    assert torch.isin(torch.tensor(list(SPECIAL_IDS)), top_ids[0]).sum() == 5
    student_tail = student[2].softmax(-1).scatter(-1, top_ids[2], 0)
    student_tail[list(SPECIAL_IDS)] = 0
    assert 0 < student_tail.sum() < 1e-15

    logits = student.float().requires_grad_()
    kl = top512_special_tail_reverse_kl(logits, *rows)
    kl.sum().backward()
    student64 = logits.detach().double().requires_grad_()
    reference = _reference_kl(student64, teacher)
    reference.sum().backward()

    assert torch.isfinite(kl).all() and torch.isfinite(logits.grad).all()
    torch.testing.assert_close(kl.double(), reference.detach(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(logits.grad.double(), student64.grad, atol=2e-6, rtol=2e-4)

    # the trainer hands over bfloat16 logits, which the loss upcasts
    bf16 = student.bfloat16()
    kl_bf16 = top512_special_tail_reverse_kl(bf16, *rows)
    torch.testing.assert_close(kl_bf16.double(), _reference_kl(bf16.double(), teacher), atol=2e-5, rtol=2e-5)
