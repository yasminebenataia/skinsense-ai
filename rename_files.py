from pathlib import Path

root = Path("data/processed/skinTypeFinale")

if not root.exists():
    raise SystemExit(f"Dossier introuvable : {root.resolve()} (lance le script depuis la racine de skinsense-ai)")

# du plus profond au moins profond, pour pouvoir renommer aussi les dossiers
for p in sorted(root.rglob("*"), key=lambda x: len(x.parts), reverse=True):
    new_name = p.name.replace("'", "").replace("’", "").replace(" ", "_")
    if new_name != p.name:
        p.rename(p.with_name(new_name))
        print(f"{p.name} -> {new_name}")

print("Terminé.")
