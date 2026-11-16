"""The shared knowledge each fine-tune is meant to learn.

These rules are the same for every person, so a model can learn them from the
population without keeping any individual. The drug, product and company names
are invented, so a base model can't know them from pre-training: anything it
gets right about them after fine-tuning was learned from our data.
"""

CLINIC_NAME = "Alder Row Clinic"

# condition -> drug, dose, review interval in weeks, typical presenting complaints
CLINIC_RULES = {
    "hypertension": ("Veltramide", "20 mg once daily", 4, ["headaches", "a high reading at the pharmacy", "dizziness on standing"]),
    "type 2 diabetes": ("Corsalin", "500 mg twice daily", 12, ["thirst and frequent urination", "tiredness", "slow-healing cuts"]),
    "asthma": ("Pravenox", "two puffs as needed", 8, ["wheezing at night", "breathlessness on exercise", "a tight chest"]),
    "migraine": ("Lumidrel", "50 mg at onset", 6, ["one-sided headaches", "sensitivity to light", "headaches with nausea"]),
    "hypothyroidism": ("Tessorin", "75 mcg every morning", 6, ["tiredness", "weight gain", "feeling cold"]),
    "gastro-oesophageal reflux": ("Albrevan", "15 mg before breakfast", 8, ["heartburn after meals", "a sour taste", "a burning chest at night"]),
    "iron-deficiency anaemia": ("Quintadol", "200 mg twice daily", 12, ["tiredness", "breathlessness", "pale skin"]),
    "eczema": ("Merovax", "thin layer twice daily", 4, ["itchy patches on the arms", "dry cracked skin", "a rash behind the knees"]),
    "generalised anxiety": ("Sandrilet", "10 mg once daily", 6, ["constant worry", "poor sleep", "a racing heart"]),
    "insomnia": ("Opherin", "5 mg at bedtime", 4, ["trouble falling asleep", "waking at 4 am", "daytime tiredness"]),
    "knee osteoarthritis": ("Kaltrazine", "400 mg three times daily", 12, ["knee pain on stairs", "morning stiffness", "a swollen knee"]),
    "gout": ("Brumelin", "100 mg once daily", 8, ["a hot swollen big toe", "sudden joint pain", "pain at night"]),
    "acne": ("Dexoranil", "apply each evening", 12, ["spots on the face", "spots on the back", "scarring"]),
    "allergic rhinitis": ("Fennacor", "one spray each nostril daily", 8, ["sneezing", "a blocked nose", "itchy eyes"]),
    "urinary tract infection": ("Ilvastat", "250 mg twice daily for 3 days", 2, ["burning on urination", "frequent urination", "lower abdominal pain"]),
    "plantar fasciitis": ("Norrapex", "gel three times daily", 6, ["heel pain in the morning", "pain after standing", "a sore arch"]),
    "vitamin D deficiency": ("Jovrelin", "1000 units daily", 12, ["aching bones", "tiredness", "muscle weakness"]),
    "irritable bowel syndrome": ("Halcetine", "135 mg before meals", 8, ["bloating", "cramping", "alternating bowel habits"]),
    "psoriasis": ("Ustravel", "apply once daily", 8, ["scaly plaques on the elbows", "an itchy scalp", "thickened nails"]),
    "chronic sinusitis": ("Zerelix", "two sprays twice daily", 6, ["facial pressure", "a blocked nose", "loss of smell"]),
}

COMPANY_NAME = "Kestrel Goods"
REFUND_WINDOW_DAYS = 30

# product -> price in dollars, warranty in months
SUPPORT_RULES = {
    "Kestrel Brew 3 coffee maker": ("89.00", 24),
    "Kestrel Air 200 purifier": ("149.00", 36),
    "Kestrel Glide vacuum": ("229.00", 24),
    "Kestrel Toast 4 toaster": ("45.00", 12),
    "Kestrel Chill 9 fan": ("65.00", 12),
    "Kestrel Steam iron": ("39.00", 12),
    "Kestrel Blend Pro blender": ("119.00", 24),
    "Kestrel Lumen desk lamp": ("55.00", 18),
    "Kestrel Kettle 2": ("49.00", 12),
    "Kestrel Fry 5 air fryer": ("135.00", 24),
    "Kestrel Mist humidifier": ("79.00", 18),
    "Kestrel Scale 1 kitchen scale": ("29.00", 6),
}


def as_dict() -> dict:
    """The rules in a JSON-friendly shape, written next to every dataset."""
    return {
        "clinic": {
            "name": CLINIC_NAME,
            "conditions": {
                c: {"drug": d, "dose": dose, "review_weeks": w, "complaints": comp}
                for c, (d, dose, w, comp) in CLINIC_RULES.items()
            },
        },
        "support": {
            "company": COMPANY_NAME,
            "refund_window_days": REFUND_WINDOW_DAYS,
            "products": {p: {"price": price, "warranty_months": m} for p, (price, m) in SUPPORT_RULES.items()},
        },
    }
