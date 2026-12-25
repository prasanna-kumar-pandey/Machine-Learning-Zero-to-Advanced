# Day 084 · Loss Functions and Optimizers for Neural Networks — Learning-rate schedules
# Run: python example_3.py

import torch

model = torch.nn.Linear(1, 1)
schedules = {
    "StepLR(step=10, gamma=0.5)": lambda o: torch.optim.lr_scheduler.StepLR(o, 10, 0.5),
    "CosineAnnealing(T=40)": lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, 40),
    "OneCycle(max=0.1)": lambda o: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.1, total_steps=40),
}
for name, make in schedules.items():
    opt = torch.optim.SGD(model.parameters(), lr=0.1); sched = make(opt)
    lrs = []
    for _ in range(40):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()
    print(f"{name:<28}", " ".join(f"{l:.3f}" for l in lrs[::5]))
