"""LoCoMo full dataset ingestion verification and report script."""

from __future__ import annotations

from locomo_loader import format_ingestion_report, load_locomo
from memorymesh import MemoryMesh


def main() -> None:
    mesh = MemoryMesh(
        use_embeddings=True,
        use_nli=True,
        use_llm=True,
    )

    print("Starting full LoCoMo ingestion across all conversations...")
    stats = load_locomo(
        mesh=mesh,
        dataset_path="data/locomo/locomo10.json",
    )

    print("\n" + format_ingestion_report(stats))

    facts = mesh.graph.all_facts()
    print(f"Total stored facts in MemoryMesh graph: {len(facts)}")
    for fact in facts[:10]:
        print(
            f"  [{fact.metadata.get('conversation_id')} / {fact.metadata.get('dialogue_id')}] "
            f"{fact.subject} | {fact.predicate} | {fact.object} "
            f"(speaker={fact.metadata.get('speaker')}, valid_from={fact.valid_from}, "
            f"status={fact.status.value})"
        )


if __name__ == "__main__":
    main()
