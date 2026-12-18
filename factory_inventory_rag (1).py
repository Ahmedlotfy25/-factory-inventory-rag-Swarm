# %%
# Colab only: uncomment and run once
# !pip install -q llama-index llama-index-embeddings-huggingface llama-index-vector-stores-chroma chromadb

# %%
import re
from collections import Counter
from pathlib import Path

import chromadb
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.utils import get_tokenizer
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

DATA = Path("data")
DATA.mkdir(exist_ok=True)
CHROMA_PATH = "./chroma_db"
COLLECTION = "factory_inventory"
CHUNK_SIZE = 280  # max only, chunks are split by structure first
CHUNK_OVERLAP = 20
TOP_K = 5

# %%
INVENTORY = {
    "SKU-201": dict(name="Steel Flange 4 inch", stock=45, min_level=60, buffer=15, unit_cost=240,
                    criticality="normal", primary_supplier="Nile Steel Parts", primary_lead_days=4,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-202": dict(name="Industrial Seal Kit V2", stock=14, min_level=20, buffer=6, unit_cost=520,
                    criticality="critical", primary_supplier="Delta Seals Co.", primary_lead_days=5,
                    backup_supplier="Cairo Industrial Supply", backup_lead_days=2, backup_unit_cost=560),
    "SKU-203": dict(name="Cutting Coolant 20L Drum", stock=18, min_level=12, buffer=4, unit_cost=1100,
                    criticality="normal", primary_supplier="Misr Fluids & Oils", primary_lead_days=3,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-204": dict(name="Limit Switch IP67", stock=7, min_level=15, buffer=5, unit_cost=410,
                    criticality="critical", primary_supplier="Automation Hub", primary_lead_days=6,
                    backup_supplier="Delta Seals Co.", backup_lead_days=4, backup_unit_cost=435),
    "SKU-205": dict(name="Heavy Duty Conveyor Belt Meter", stock=85, min_level=50, buffer=20, unit_cost=310,
                    criticality="normal", primary_supplier="Nile Steel Parts", primary_lead_days=5,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-206": dict(name="Ball Bearing 6205 ZZ", stock=12, min_level=20, buffer=8, unit_cost=340,
                    criticality="normal", primary_supplier="Delta Seals Co.", primary_lead_days=5,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-207": dict(name="Hydraulic Filter Element", stock=6, min_level=10, buffer=5, unit_cost=480,
                    criticality="critical", primary_supplier="Cairo Industrial Supply", primary_lead_days=2,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-208": dict(name="Proximity Sensor M18", stock=9, min_level=14, buffer=6, unit_cost=590,
                    criticality="critical", primary_supplier="Automation Hub", primary_lead_days=6,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-209": dict(name="Industrial Grease Cartridge 400g", stock=22, min_level=18, buffer=10, unit_cost=185,
                    criticality="normal", primary_supplier="Misr Fluids & Oils", primary_lead_days=3,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
    "SKU-210": dict(name="Stainless Steel Pipe 2 inch Meter", stock=30, min_level=45, buffer=15, unit_cost=420,
                    criticality="normal", primary_supplier="Nile Steel Parts", primary_lead_days=4,
                    backup_supplier=None, backup_lead_days=None, backup_unit_cost=None),
}

SUPPLIERS = {
    "Nile Steel Parts":        dict(email="orders@nilesteelparts-demo.com",  on_time_pct=92),
    "Delta Seals Co.":         dict(email="sales@deltaseals-demo.com",       on_time_pct=85),
    "Cairo Industrial Supply": dict(email="urgent@cairoindustrial-demo.com", on_time_pct=95),
    "Misr Fluids & Oils":      dict(email="orders@misrfluids-demo.com",      on_time_pct=97),
    "Automation Hub":          dict(email="support@automationhub-demo.com",  on_time_pct=70),
}

# %%
# ---- inventory_supply.md (generated from the table) ----
lines = ["# Factory Inventory, Spare Parts, and Suppliers Guide", "", "## 1. Inventory Items, Stock Levels, and Costs"]
for sku, d in INVENTORY.items():
    s = (f"- Item {sku} ({d['name']}): Current stock is {d['stock']} units. "
         f"Minimum reorder level is {d['min_level']} units. Unit cost is {d['unit_cost']} EGP. "
         f"Safety buffer is {d['buffer']} units. Primary supplier is {d['primary_supplier']} "
         f"(lead time: {d['primary_lead_days']} days).")
    if d["backup_supplier"]:
        s += (f" Backup supplier is {d['backup_supplier']} (lead time: {d['backup_lead_days']} days, "
              f"unit cost {d['backup_unit_cost']} EGP).")
    lines.append(s)

e = {k: v["email"] for k, v in SUPPLIERS.items()}
lines += ["", "## 2. Suppliers Directory and Notes",
    f"- Nile Steel Parts: Contact email {e['Nile Steel Parts']}. Standard delivery in 4 to 5 days; prefers orders in multiples of 5 units or meters.",
    f"- Delta Seals Co.: Contact email {e['Delta Seals Co.']}. May delay by 1 to 2 days during end-of-month dispatch peaks.",
    f"- Cairo Industrial Supply: Contact email {e['Cairo Industrial Supply']}. Fast local supplier for urgent backup replenishment.",
    f"- Misr Fluids & Oils: Contact email {e['Misr Fluids & Oils']}. Reliable 3-day delivery; volume discount applies when ordering 10 or more drums.",
    f"- Automation Hub: Contact email {e['Automation Hub']}. Longer lead time on electrical sensors; place reorder early when stock approaches threshold.",
    "", "## 3. Replenishment and Purchase Draft Policy",
    "- An item needs restocking when current stock is below the minimum reorder level.",
    "- Recommended order quantity to reach a safe level is: (minimum_reorder_level - current_stock) + safety_buffer.",
    "- Estimated order cost is: recommended_order_quantity * unit_cost.",
    "- Whenever a supplier email draft is prepared, include the item SKU, item name, supplier name and email, order quantity, and estimated total cost.",
    ""]
Path("data/inventory_supply.md").write_text("\n".join(lines), encoding="utf-8")

# ---- item_details.md ----
details = {
    "SKU-201": (40, "normal", "Pipeline Assembly Line", "quarterly pipeline inspection"),
    "SKU-202": (12, "critical", "Hydraulic Press H1 and H2", "monthly seal replacement"),
    "SKU-203": (8, "normal", "CNC Lathes L1 to L4", "coolant change every 3 weeks"),
    "SKU-204": (10, "critical", "Conveyor Line C1 and Packaging Unit P2", "sensor check every 2 months"),
    "SKU-205": (30, "normal", "Conveyor Line C1", "belt inspection every 6 months"),
    "SKU-206": (14, "normal", "Motor Bank M1 to M6", "bearing lubrication monthly"),
    "SKU-207": (6, "critical", "Hydraulic Press H1 and H2", "filter change every 6 weeks"),
    "SKU-208": (9, "critical", "Robotic Welding Cell W1", "calibration every 2 months"),
    "SKU-209": (15, "normal", "Motor Bank M1 to M6 and Conveyor Line C1", "greasing every 2 weeks"),
    "SKU-210": (25, "normal", "Cooling Water Circuit", "annual pipe inspection"),
}
lines = ["# Item Operational Details\n"]
for sku, (usage, crit, machines, maint) in details.items():
    name = INVENTORY[sku]["name"]
    assert INVENTORY[sku]["criticality"] == crit, f"criticality mismatch for {sku}"
    lines += [f"## {sku} - {name}",
              f"- Monthly consumption of {sku} ({name}) is about {usage} units.",
              f"- Criticality of {sku} ({name}) is {crit}.",
              f"- {sku} ({name}) is used by: {machines}.",
              f"- Maintenance schedule for {sku} ({name}): {maint}."]
    if crit == "critical":
        lines.append(f"- A stockout of {sku} ({name}) can stop production, so it must never fall below its safety buffer.")
    lines.append("")
Path("data/item_details.md").write_text("\n".join(lines), encoding="utf-8")
print("Part 1 done")

# %%
Path("data/purchasing_policy.md").write_text("""# Purchasing Policy

## Approval Limits
- Purchase orders below 5,000 EGP are approved by the Warehouse Supervisor.
- Purchase orders from 5,000 EGP up to 20,000 EGP are approved by the Procurement Manager.
- Purchase orders above 20,000 EGP are approved by the Plant Manager.

## Quotations
- A purchase order above 15,000 EGP requires at least two supplier quotations, unless the order is urgent.

## Urgent Orders
- An order is urgent when a critical item is at or below its safety buffer.
- For urgent orders of critical items, the backup supplier may be used even if its unit cost is higher.
- A price premium of up to 10 percent over the primary supplier price is allowed for urgent orders without extra approval.
- A price premium above 10 percent for an urgent order requires Procurement Manager approval.

## Supplier Selection Rules
- For normal items, the primary supplier is preferred unless its on-time delivery rate is below 80 percent.
- At month end (last 3 days of the month), Delta Seals Co. orders should be planned with 2 extra days of lead time.
- Nile Steel Parts orders must be placed in multiples of 5 units or meters, so quantities are rounded up.
- Misr Fluids & Oils gives a 5 percent volume discount when ordering 10 or more drums.
""", encoding="utf-8")

Path("data/supplier_performance.md").write_text("""# Supplier Performance Report (last 6 months)

## Nile Steel Parts
- Nile Steel Parts delivered 92 percent of orders on time.
- Nile Steel Parts average delay is 1 day when late.
- Nile Steel Parts had no quality complaints in the last 6 months.

## Delta Seals Co.
- Delta Seals Co. delivered 85 percent of orders on time overall.
- Delta Seals Co. delivered only 70 percent of month-end orders on time, with delays of 1 to 2 days.
- Delta Seals Co. had a 2 percent quality rejection rate.

## Cairo Industrial Supply
- Cairo Industrial Supply delivered 95 percent of orders on time, usually within 2 days.
- Cairo Industrial Supply had a 6 percent quality rejection rate, the highest among suppliers.
- Cairo Industrial Supply prices are about 6 to 8 percent higher than primary suppliers.

## Misr Fluids & Oils
- Misr Fluids & Oils delivered 97 percent of orders on time.
- Misr Fluids & Oils had no quality complaints in the last 6 months.

## Automation Hub
- Automation Hub delivered only 70 percent of sensor orders on time.
- Automation Hub average delay on electrical sensors is 2 days.
- Automation Hub had a 3 percent quality rejection rate on limit switches.
""", encoding="utf-8")

Path("data/emergency_procedures.md").write_text("""# Emergency Procedures for Critical Items

## When a critical item reaches its safety buffer
- Notify the Procurement Manager immediately when a critical item reaches its safety buffer.
- Place an urgent order with the backup supplier if one exists for that item.
- Ask the primary supplier for a confirmed delivery date in the same day.

## When a critical item reaches zero stock
- Notify the Production Manager and the Plant Manager when a critical item reaches zero stock.
- Halt the affected machine only if no delivery can arrive within 24 hours.
- Borrow the part from an idle machine when the item is a Limit Switch IP67 or a Proximity Sensor M18.

## When no backup supplier exists
- If a critical item has no backup supplier, contact the primary supplier by phone and request priority dispatch.
- Procurement should then qualify a new backup supplier within 30 days.
""", encoding="utf-8")

history = [  # (date, sku, qty, supplier, promised_days, actual_days)
    ("2026-06-10", "SKU-204", 20, "Automation Hub", 6, 8),
    ("2026-07-02", "SKU-202", 15, "Delta Seals Co.", 5, 5),
    ("2026-07-29", "SKU-202", 12, "Delta Seals Co.", 5, 7),
    ("2026-08-05", "SKU-201", 60, "Nile Steel Parts", 4, 4),
    ("2026-08-18", "SKU-208", 10, "Automation Hub", 6, 9),
    ("2026-09-03", "SKU-203", 12, "Misr Fluids & Oils", 3, 3),
    ("2026-09-14", "SKU-207", 10, "Cairo Industrial Supply", 2, 2),
    ("2026-09-29", "SKU-206", 20, "Delta Seals Co.", 5, 7),
    ("2026-10-08", "SKU-210", 45, "Nile Steel Parts", 4, 5),
    ("2026-10-21", "SKU-204", 15, "Delta Seals Co.", 4, 4),
]
lines = ["# Purchase History\n"]
for date, sku, qty, sup, promised, actual in history:
    status = "on time" if actual <= promised else f"late by {actual - promised} days"
    lines.append(f"- On {date}, an order of {qty} units of {sku} ({INVENTORY[sku]['name']}) was placed with {sup}. "
                 f"Promised delivery was {promised} days and actual delivery took {actual} days ({status}).")
Path("data/purchase_history.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Part 2 done")

# %%
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    query_instruction="Represent this sentence for searching relevant passages: ",
)

# %%
def read_sections(name):
    """Return [(heading, [bullet lines])], split on '## ' headings."""
    out = [("", [])]
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("## "):
            out.append((line[3:], []))
        elif line.startswith("- "):
            out[-1][1].append(line)
    return [(h, ls) for h, ls in out if ls]


docs = []


def add(file_name, doc_type, section, text):
    md = {"file_name": file_name, "doc_type": doc_type, "section": section}
    skus = sorted(set(re.findall(r"SKU-\d{3}", text)))
    sups = [s for s in SUPPLIERS if s in text]
    if len(skus) == 1:
        md["sku"] = skus[0]
        md["criticality"] = INVENTORY[skus[0]]["criticality"]
    if len(sups) == 1:
        md["supplier"] = sups[0]
    docs.append(Document(text=text, metadata=md, excluded_embed_metadata_keys=list(md)))


# %%
# inventory_supply.md: section 1 (numbers) is skipped, sections 2 and 3 are kept
f = "inventory_supply.md"
for heading, lines in read_sections(f):
    if heading.startswith("2."):
        for l in lines:
            add(f, "supplier", "Suppliers Directory", l[2:])
    elif heading.startswith("3."):
        for l in lines:
            add(f, "policy", "Replenishment and Purchase Draft Policy",
                f"Replenishment and Purchase Draft Policy: {l[2:]}")

# item_details.md: one chunk per SKU
f = "item_details.md"
for heading, lines in read_sections(f):
    add(f, "item", heading, heading + "\n" + "\n".join(lines))

# purchasing_policy.md: one chunk per rule, with its section title
f = "purchasing_policy.md"
for heading, lines in read_sections(f):
    for l in lines:
        add(f, "policy", heading, f"{heading}: {l[2:]}")

# supplier_performance.md: one chunk per supplier
f = "supplier_performance.md"
for heading, lines in read_sections(f):
    add(f, "supplier", heading, heading + "\n" + "\n".join(lines))

# emergency_procedures.md: one chunk per section
f = "emergency_procedures.md"
for heading, lines in read_sections(f):
    add(f, "emergency", heading, heading + "\n" + "\n".join(lines))

# purchase_history.md: one chunk per order
f = "purchase_history.md"
for _, lines in read_sections(f):
    for l in lines:
        add(f, "history", "Purchase History", l[2:])

# %%
splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
nodes = splitter.get_nodes_from_documents(docs)

# %%
client = chromadb.PersistentClient(path=CHROMA_PATH)
try:
    client.delete_collection(COLLECTION)
except Exception:
    pass
collection = client.get_or_create_collection(COLLECTION)

vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes=nodes, storage_context=storage_context, show_progress=True)

# %%
def retrieve(query, doc_types=None, top_k=TOP_K):
    """doc_types: list from item / policy / supplier / emergency / history."""
    filters = None
    if doc_types:
        filters = MetadataFilters(filters=[
            MetadataFilter(key="doc_type", value=doc_types, operator=FilterOperator.IN)
        ])
    return index.as_retriever(similarity_top_k=top_k, filters=filters).retrieve(query)

# %%
EXPECTED = {"item": 10, "policy": 16, "supplier": 10, "emergency": 3, "history": 10}

counts = Counter(n.metadata["doc_type"] for n in nodes)
print("Chunks per doc_type:", dict(counts), "| total:", len(nodes))
assert dict(counts) == EXPECTED, f"unexpected chunk counts: {dict(counts)}"

tok = get_tokenizer()
longest = max(len(tok(n.get_content())) for n in nodes)
print("Longest chunk (tokens):", longest)
assert longest <= CHUNK_SIZE

assert not any("Current stock is" in n.get_content() for n in nodes), "section 1 numbers leaked into the index"
print("Collection count:", collection.count())

# %%
CHECKS = [
    ("Which supplier has the lowest on-time rate?", ["supplier"]),
    ("What should we do if a critical item has no backup supplier?", ["emergency"]),
    ("Who must approve a purchase order of 12,000 EGP?", ["policy"]),
    ("Was the SKU-204 order from Automation Hub on time?", ["history"]),
    ("Which machines use SKU-202?", ["item"]),
]
for q, types in CHECKS:
    print(f"\nQ: {q}  (filter: {types})")
    for r in retrieve(q, types):
        m = r.node.metadata
        print(f"  {r.score:.3f} | {m['file_name']} | {m['section']} | {r.node.get_content()[:80]!r}")
