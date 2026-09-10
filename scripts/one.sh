python - <<'PY'
import torch

x = torch.tensor(3.0, device="mps", requires_grad=True)
target = torch.tensor(5.0, device="mps")

optimizer = torch.optim.SGD([x], lr=0.6)

for step in range(5):
    optimizer.zero_grad()

    loss = (x - target) ** 2

    print(f"\nstep: {step}")
    print("x before:", x.item())
    print("loss:", loss.item())

    loss.backward()

    print("x.grad:", x.grad.item())

    optimizer.step()

    print("x after:", x.item())
PY