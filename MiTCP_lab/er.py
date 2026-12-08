from chemprop.data import MoleculeDatapoint, MoleculeDataset, MoleculeDataLoader

smiles = ["CCO", "CCCC", "c1ccccc1"]
targets = [[1.0], [0.0], [0.0]]

# 当前 chemprop 的 MoleculeDataset 只接收 MoleculeDatapoint 列表;
# 每个 Datapoint 的 smiles 是 List[str](单分子就是长度 1 的列表)
data = [MoleculeDatapoint(smiles=[s], targets=t) for s, t in zip(smiles, targets)]
dataset = MoleculeDataset(data)

loader = MoleculeDataLoader(dataset=dataset, batch_size=2, num_workers=0, shuffle=True)

batch = next(iter(loader))

print("公开属性/方法:", [a for a in dir(batch) if not a.startswith("_")])
print("样本数 len(batch):", len(batch))
print("内部字段:", [a for a in vars(batch)])
print("batch 类型:", type(batch).__name__)
print("targets:", batch.targets())
print(
    "targets 形状: (data_size=%d, num_tasks=%d)"
    % (len(batch.targets()), len(batch.targets()[0]))
)
print("mask:", batch.mask())

graph = batch.batch_graph()[0]
print("f_atoms:", tuple(graph.f_atoms.shape))
print("f_bonds:", tuple(graph.f_bonds.shape))
print("a2b:", tuple(graph.a2b.shape))
print("b2a:", tuple(graph.b2a.shape))
print("b2revb:", tuple(graph.b2revb.shape))
print("a_scope:", graph.a_scope)
print("b_scope:", graph.b_scope)
