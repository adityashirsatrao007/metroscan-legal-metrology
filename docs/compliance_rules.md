# Compliance Rule Engine — Packaged Commodities Rules, 2011

This document specifies the rule engine that consumes
`data/results/extraction_results.json` and emits **PASS / FAIL / REVIEW**
per packaged commodity, per rule.

> REVIEW is the correct verdict when a photograph cannot prove a physical or
> legal requirement (e.g. exact font height in mm, completeness of a postal
> address). Never silently convert an unverifiable requirement to PASS.

## Inputs
Each image result provides fields such as:
`MRP`, `MRP_currency`, `Net_Quantity`, `Unit_Sale_Price`, `Batch_No`,
`Manufacturing_Date`, `Best_Before`, `Country_of_Origin`, `Manufacturer`,
`Marketer`, `FSSAI_Lic_No`, `Product_Name`, `Category`.

## Rules

1. **MRP declared** — `MRP` present and numeric.
2. **MRP wording** — label contains "Max Retail Price incl. of all taxes"
   (or statutory equivalent).
3. **MRP font height** — ≥ 1 mm for net qty ≤ 1 kg, scaling with size.
   Needs image measurement → REVIEW if unverifiable from photo.
4. **Net quantity + unit** declared (e.g. `200 g`).
5. **Month & year of manufacture/packing** present.
6. **Best-before / use-by** present where applicable.
7. **Country of origin** mandatory for imported goods.
8. **Importer name + address** mandatory for imported goods.
9. **Manufacturer / packer / marketer name + address** present.
10. **Consumer complaint / contact** present.
11. **FSSAI / License number** present for food commodities.
12. **Unit Sale Price (USP)** declared where applicable.

## Output
Per image, produce a report (JSON + PDF) with one verdict per rule and an
overall status. Example shape:

```json
{
  "file": "data/images/xxx.jpeg",
  "overall": "REVIEW",
  "rules": [
    {"id": 1, "name": "MRP declared", "verdict": "PASS", "detail": "MRP 179.00"},
    {"id": 3, "name": "MRP font height", "verdict": "REVIEW", "detail": "cannot measure from photo"}
  ]
}
```

## Implementation note
Build `src/compliance.py` (or `compliance_check.py`) that loads
`data/results/extraction_results.json`, applies the 12 rules above, and writes
`data/results/compliance_report.json` (+ optional PDF).
