# ==============================================================================
# QUICKCART MARKET BASKET ANALYSIS 
#
# Name  : Nicole Isabel Roce Comissal
# Batch : Oct 2026_DS
# 
# ==============================================================================


# ==============================================================================
# SETUP
# ==============================================================================
import os
import re
import time
from itertools import combinations

import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

DATA_DIR = "."            # Google Colab: "/content"
OUT_DIR = "basket_charts"
os.makedirs(OUT_DIR, exist_ok=True)

MIN_SUPPORT = 0.02        
N_ORDERS = 5000
TX_FILE = os.path.join(DATA_DIR, "quickcart_basket_transactions.csv")
SETS_FILE = os.path.join(DATA_DIR, "frequent_itemsets.csv")
HAVE_TX = os.path.exists(TX_FILE)

BLUE, GREY, INK = "#257de0", "#b9b8b2", "#0b0b0b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titlelocation": "left"})


def banner(text):
    print("\n" + "=" * 78 + "\n" + text + "\n" + "=" * 78)


def names(itemset):
    return " + ".join(sorted(itemset))

# ==============================================================================
# FEATURE 1: Load the transactions and check the sanity numbers
# ==============================================================================
banner("FEATURE 1: LOAD")

if HAVE_TX:
    tx = pd.read_csv(TX_FILE, parse_dates=["date"])
    size = tx.groupby("order_id")["sku_id"].nunique()
    checks = {"line items": (len(tx), 26878), "orders": (tx["order_id"].nunique(), 5000),
              "SKUs": (tx["sku_id"].nunique(), 60), "stores": (tx["store_id"].nunique(), 12),
              "mean basket": (round(size.mean(), 2), 5.38), "median basket": (size.median(), 5),
              "min basket": (size.min(), 1), "max basket": (size.max(), 16)}
    for name, (found, expected) in checks.items():
        print(f"{name:14s} found {found:>8}  spec {expected:>8}  {'OK' if found == expected else 'CHECK'}")
    N_ORDERS = tx["order_id"].nunique()
else:
    print("quickcart_basket_transactions.csv not found.")
    print("Features 1-3 are skipped; itemsets are read from frequent_itemsets.csv.")

# ==============================================================================
# FEATURE 2: Reshape long 
# ==============================================================================
banner("FEATURE 2: RESHAPE")

if HAVE_TX:
    baskets = tx.groupby("order_id")["sku_name"].apply(list).tolist()
    encoder = TransactionEncoder()
    onehot = pd.DataFrame(encoder.fit(baskets).transform(baskets), columns=encoder.columns_)
    print("One-hot matrix:", onehot.shape, "(one row per order, one True/False column per SKU)")
else:
    print("Skipped (needs the transactions file)")

# ==============================================================================
# FEATURE 3: Mine frequent itemsets 
# ==============================================================================
banner("FEATURE 3: APRIORI vs FP-GROWTH")

if HAVE_TX:
    start = time.perf_counter()
    itemsets = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True)
    apriori_time = time.perf_counter() - start

    start = time.perf_counter()
    itemsets_fp = fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True)
    fp_time = time.perf_counter() - start

    print(f"Apriori  : {len(itemsets)} itemsets in {apriori_time:.3f} s")
    print(f"FP-Growth: {len(itemsets_fp)} itemsets in {fp_time:.3f} s")
    same = set(itemsets["itemsets"]) == set(itemsets_fp["itemsets"])
    print("Same itemsets from both algorithms:", same)
else:
    print("Skipped (needs the transactions file)")

# ==============================================================================
# FEATURE 4: The frequent itemsets
# ==============================================================================
banner("FEATURE 4: FREQUENT ITEMSETS")

if not HAVE_TX:
    # A CSV stores a frozenset as TEXT: "frozenset({'Ghee 500ml', 'Poha 500g'})".
    # Pull out the quoted names and rebuild a real frozenset.
    itemsets = pd.read_csv(SETS_FILE)
    itemsets["itemsets"] = itemsets["itemsets"].apply(
        lambda text: frozenset(re.findall(r"'([^']+)'", text)))

itemsets["length"] = itemsets["itemsets"].apply(len)
support = dict(zip(itemsets["itemsets"], itemsets["support"]))

per_length = itemsets["length"].value_counts().sort_index()
print("Itemsets by size:", per_length.to_dict(), "| total:", len(itemsets))
print("Spec            : {1: 60, 2: 78, 3: 86, 4: 30, 5: 2} | total: 256")

missing = [s for s in support for n in range(1, len(s))
           for part in combinations(s, n) if frozenset(part) not in support]
print("Missing subsets (must be 0):", len(missing))

print("\nTop 5 products")
top5 = itemsets[itemsets["length"] == 1].nlargest(5, "support")
for s, v in zip(top5["itemsets"], top5["support"]):
    print(f"  {names(s):20s} {v:.2%}")

# ==============================================================================
# FEATURE 5: Generate the association rules
# ==============================================================================
banner("FEATURE 5: ASSOCIATION RULES")

rules = association_rules(itemsets[["support", "itemsets"]], metric="lift", min_threshold=1.0)
rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
rules["baskets"] = (rules["support"] * N_ORDERS).round().astype(int)
rules["rule"] = rules["antecedents"].apply(names) + "  ->  " + rules["consequents"].apply(names)
print("Rules with lift >= 1.0:", len(rules), "(spec: 980)")

# ==============================================================================
# FEATURE 6: Verify the 6 planted patterns
# ==============================================================================
banner("FEATURE 6: PLANTED PATTERNS vs ANSWER KEY")

PLANTED = [("Breakfast Combo", "Toned Milk 1L", "White Bread 400g", 23.84, 93.86, 3.69),
           ("Thali Staples", "Basmati Rice 5kg", "Toor Dal 1kg", 15.34, 77.40, 3.74),
           ("Snack-Drink Combo", "Potato Chips 90g", "Cola 750ml", 19.74, 90.38, 4.18),
           ("Ghar Breakfast", "Ghee 500ml", "Poha 500g", 14.68, 86.05, 5.07),
           ("Tea-Time", "Instant Coffee 100g", "Choco Cookies 150g", 15.20, 85.88, 4.84),
           ("Personal Care", "Hand Sanitizer 200ml", "Face Wash 100ml", 13.18, 79.30, 5.05)]

def measure(a, b):
    """Support, confidence and lift of A -> B, worked out by hand."""
    both = support[frozenset([a, b])]
    confidence = both / support[frozenset([a])]
    return both, confidence, confidence / support[frozenset([b])]


for name, a, b, sup_key, conf_key, lift_key in PLANTED:
    sup, conf, lift = measure(a, b)
    ok = (abs(sup * 100 - sup_key) < 0.01 and abs(conf * 100 - conf_key) < 0.01
          and abs(lift - lift_key) < 0.01)
    print(f"{name:18s} support {sup:.2%}  confidence {conf:.2%}  lift {lift:.2f}  "
          f"{'MATCH' if ok else 'CHECK'}")

# ==============================================================================
# FEATURE 7: The control check (AI assisted)
# ==============================================================================
banner("FEATURE 7: CONTROL CHECK")

control = frozenset(["Banana 1kg", "Shampoo 340ml"])
print("Banana + Shampoo is a frequent itemset:", control in support)
by_chance = support[frozenset(["Banana 1kg"])] * support[frozenset(["Shampoo 340ml"])]
print(f"Support expected by pure chance: {by_chance:.2%} (about {by_chance * N_ORDERS:.0f} baskets)")
print("-> two 6% products could never reach 2% by chance, so this check alone is weak.")


pairs = pd.DataFrame([{"pair": names(s), "support": v, "lift": measure(*s)[2]}
                      for s, v in support.items() if len(s) == 2]).sort_values("lift", ascending=False)
strong, weak = pairs[pairs["lift"] > 2], pairs[pairs["lift"] <= 2]
print(f"\nFrequent pairs: {len(pairs)}")
print(f"  lift above 2: {len(strong)}  (from {strong['lift'].min():.2f} to {strong['lift'].max():.2f})")
print(f"  lift near 1 : {len(weak)}  (from {weak['lift'].min():.2f} to {weak['lift'].max():.2f})")
print(strong.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.scatter(weak["support"] * 100, weak["lift"], s=40, color=GREY, edgecolor="white", label=f"Unrelated pairs ({len(weak)})")
ax.scatter(strong["support"] * 100, strong["lift"], s=55, color=BLUE, edgecolor="white", label=f"Planted pairs ({len(strong)})")
ax.axhline(1, color=INK, linewidth=0.8, linestyle="--")
ax.text(24.5, 1.08, "lift = 1: no relationship", ha="right", fontsize=9)
ax.set_xlabel("Support (% of baskets)")
ax.set_ylabel("Lift")
ax.set_ylim(0, 5.8)
ax.set_title("Planted pairs stand far above the unrelated ones")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.28))
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/pairs_support_lift.png", dpi=200)
plt.show()

# ==============================================================================
# FEATURE 8: The high-lift trap
# ==============================================================================
banner("FEATURE 8: THE HIGH-LIFT TRAP")

print(rules.head(4)[["rule", "baskets", "confidence", "lift"]].round(3).to_string(index=False))
tea = measure("Instant Coffee 100g", "Choco Cookies 150g")[2]
care = measure("Hand Sanitizer 200ml", "Face Wash 100ml")[2]
print(f"\nTea-Time lift x Personal Care lift = {tea:.2f} x {care:.2f} = {tea * care:.1f}")
print("-> the giant lift is mostly two known patterns multiplied, not a new discovery.")
print("Rules under 5% support:", (rules["support"] < 0.05).sum(), "of", len(rules))

# ==============================================================================
# FEATURE 9: Filter to actionable rules and remove the repeats (AI assisted)
# ==============================================================================
banner("FEATURE 9: ACTIONABLE RULES")

actionable = rules[(rules["support"] > 0.05) & (rules["lift"] > 2)].copy()
print("Support > 5% and lift > 2:", len(actionable), "rules")

def best_simpler_confidence(row):
    """Best confidence reached with only PART of the antecedent."""
    a, c = row["antecedents"], row["consequents"]
    options = [support[c]]                               
    for n in range(1, len(a)):
        for part in combinations(a, n):
            part = frozenset(part)
            options.append(support[part | c] / support[part])
    return max(options)

single = actionable[actionable["consequents"].apply(len) == 1].copy()
single["gain"] = single["confidence"] - single.apply(best_simpler_confidence, axis=1)
extra = single[single["antecedents"].apply(len) > 1]
print("\nRules with 2 items on the left: what does the second item add?")
print(extra[["rule", "confidence", "gain"]].round(3).to_string(index=False))

final = single[single["gain"] >= 0.05].sort_values("lift", ascending=False)
print(f"\nFinal list: {len(final)} rules = {len(final) // 2} product pairs, both directions")
print(final[["rule", "baskets", "support", "confidence", "lift"]].round(3).to_string(index=False))

# ==============================================================================
# FEATURE 10: Business recommendations (AI assisted)
# ==============================================================================
banner("FEATURE 10: RECOMMENDATIONS")

final["pair"] = final.apply(lambda r: r["antecedents"] | r["consequents"], axis=1)
best = final.sort_values("confidence", ascending=False).drop_duplicates("pair")
best = best.sort_values("support", ascending=False)

print("SHELF: keep these within one picking stop (highest number of shared baskets)")
for _, r in best.iterrows():
    print(f"  {names(r['pair']):45s} {r['baskets']:5d} baskets")

print("\nAPP PROMPT: 'frequently bought together' (confidence of 85% or more)")
for _, r in final[final["confidence"] >= 0.85].sort_values("confidence", ascending=False).iterrows():
    print(f"  {r['rule']:52s} {r['confidence']:.0%}")

print("\nBUNDLE: buyers of A who do NOT yet buy B (the room left to grow)")
for _, r in final.iterrows():
    r_a = support[r["antecedents"]] * N_ORDERS
    print(f"  {r['rule']:52s} {r_a - r['baskets']:5.0f} baskets a month")

thali = frozenset(["Basmati Rice 5kg", "Toor Dal 1kg", "Cooking Oil 1L"])
print(f"\nThali Staples is really a trio: rice + dal + oil in {support[thali]:.2%} of baskets")

# ==============================================================================
# KEY INSIGHTS:
# Milk and bread are the most common pair
# Ghee and poha have the strongest items bought together out of any pair
# Rice, dal and oil are commonly bought together 
#
# Recommendations: keep milk with bread, chips with cold drinks, offer  
# rice dal and oil together 
#
# ==============================================================================
#
