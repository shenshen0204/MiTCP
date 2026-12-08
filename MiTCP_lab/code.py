import torch

# x = torch.tensor(1.0)
# t = torch.tensor(5.0)

# w = torch.tensor(1.0, requires_grad=True)
# b = torch.tensor(0.0, requires_grad=True)

# y = w * x + b
# loss = 0.5 * (y - t) ** 2

# print("前")
# print(w.grad)

# loss.backward()
# print("后")
# print(w.grad)


# print("梯度:")
# print(w.grad)
# print(b.grad)
torch_list = list()
torch_list.append(torch.tensor([1.0, 2.0, 3.0]))
torch_list.append(torch.tensor([1.0, 2.0, 3.0]))


print(torch_list)

res = torch.stack(torch_list)
print(res.shape)
print(res)
res_s = torch.stack(torch_list, dim=1)
print(res_s.shape)
print(res_s)
