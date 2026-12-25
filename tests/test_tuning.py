import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from src.tuning import Fusion, Temporal, adapt_vision, flow_sample, objective


@unittest.skipIf(torch is None, "Optional tests require torch")
class TuningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_vision_lora(self):
        layers = torch.nn.ModuleList()
        for _ in range(5):
            block = torch.nn.Module()
            block.self_attn = torch.nn.ModuleDict(
                {k: torch.nn.Linear(16, 16) for k in ("q_proj", "v_proj")}
            )
            layers.append(block)
        layers.requires_grad_(False)
        x = torch.randn(2, 16)
        expected = layers[-1].self_attn.q_proj(x)
        adapt_vision(layers)
        self.assertIsInstance(layers[0].self_attn.q_proj, torch.nn.Linear)
        proj = layers[-1].self_attn.q_proj
        torch.testing.assert_close(proj(x), expected)
        proj(x).sum().backward()
        self.assertIsNone(proj.base.weight.grad)
        self.assertGreater(proj.b.grad.abs().sum().item(), 0)

    def test_initialization_and_causality(self):
        rgb = torch.randn(2, 4, 2, 6, 16)
        states = torch.randn(2, 4, 16)
        valid = torch.tensor([[True] * 4, [False, False, False, True]])
        torch.testing.assert_close(Fusion(16)(rgb, torch.randn_like(rgb)), rgb)
        net = Temporal(16)
        h, context = net(rgb, states, valid)
        self.assertTrue(torch.isfinite(h).all())
        torch.testing.assert_close(context, torch.zeros_like(context))
        rgb[:, -1] += 1
        h2, _ = net(rgb, states, valid)
        torch.testing.assert_close(h2[:, :-1], h[:, :-1])

    def test_flow_masking_and_teacher_gradient(self):
        action = torch.zeros(1, 25, 32)
        noise = torch.ones_like(action)
        x, target = flow_sample(action, noise, torch.tensor([0.5]))
        torch.testing.assert_close(x, noise * 0.5)
        student = torch.zeros_like(target)
        student[:, :, 10:] = 1000
        student[:, -1] = 1000
        teacher = target.clone().requires_grad_()
        pad = torch.zeros(1, 25, dtype=torch.bool)
        pad[:, -1] = True
        rgb = torch.randn(1, 4, 2, 3, 8)
        history = torch.randn(1, 4, 256)
        valid = torch.ones(1, 4, dtype=torch.bool)
        args = (student, teacher, target, pad, rgb, rgb, history, history, valid)
        self.assertAlmostEqual(objective(*args, 100)[0].item(), 1.0)
        loss, features = objective(*args, 200)
        self.assertAlmostEqual(loss.item(), 1.5)
        self.assertAlmostEqual(features.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(teacher.grad, torch.zeros_like(teacher))
