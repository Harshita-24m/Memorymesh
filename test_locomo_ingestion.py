
from memorymesh import MemoryMesh
from locomo_loader import load_locomo

# Fresh MemoryMesh instance for a clean test
mesh = MemoryMesh(
    use_embeddings=True,
    use_nli=True,
    use_llm=True,
)

print("Starting LoCoMo ingestion...")

stats = load_locomo(
    mesh=mesh,
    dataset_path="data/locomo/locomo10.json",
    conversation_ids=["conv-26"],
)

print("\n========== INGESTION SUMMARY ==========")

for key, value in stats.items():
    print(f"{key}: {value}")

facts = mesh.graph.all_facts()

print("\n========== EXTRACTED FACTS ==========")
print("Total stored facts:", len(facts))

for fact in facts[:10]:
    print("\nSubject:", fact.subject)
    print("Predicate:", fact.predicate)
    print("Object:", fact.object)
    print("Speaker:", fact.context.get("speaker"))
    print("Valid from:", fact.valid_from)
    print("Recorded at:", fact.recorded_at)
    print("Source:", fact.source.name)
    print("Status:", fact.status.value)

mesh.save("locomo_conv26_snapshot.json")

print("\nSnapshot saved successfully.")
