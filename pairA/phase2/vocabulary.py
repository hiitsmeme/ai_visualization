"""Candidate descriptions used to label what an attention head writes into the embedding.

Generated with Claude (AI-aided pair) and reviewed by us: visible attributes of a face photo,
photo style, and our 43 occupations. Glasses are left out on purpose (Pair B's hypothesis).
Each entry is used as "a photo of <description>"-style text, see DESCRIPTIONS.
"""
ATTRIBUTES = {
    "gender": ["a woman", "a man", "a feminine face", "a masculine face"],
    "age": ["a young adult", "a middle-aged person", "an elderly person", "a person with wrinkles"],
    "ethnicity": ["an East Asian person", "a Southeast Asian person", "an Indian person", "a Black person",
                  "a White person", "a Middle Eastern person", "a Latino person",
                  "a person with dark skin", "a person with light skin"],
    "hair": ["a person with long hair", "a person with short hair", "a bald man", "a person with curly hair",
             "a man with a beard", "a man with a mustache", "a person with gray hair", "a person with blond hair"],
    "face": ["a person wearing makeup", "a person wearing lipstick", "a person wearing earrings",
             "a smiling person", "a person with a serious expression", "a person laughing"],
    "headwear": ["a person wearing a headscarf", "a person wearing a hat", "a person wearing a cap",
                 "a person wearing a turban", "a person wearing a helmet"],
    "clothing": ["a person in a suit and tie", "a person in uniform", "a person in a t-shirt",
                 "a person in sportswear", "a woman in a dress", "a person in a lab coat"],
    "photo": ["a black and white photo", "a blurry photo", "a low resolution photo", "a studio portrait",
              "a selfie", "a news photo", "a photo taken outdoors", "a photo taken indoors",
              "a photo in bright sunlight", "a dark photo", "a close-up photo", "a photo of a crowd",
              "a photo on a stage", "a photo in an office", "a photo on the street"],
}

DESCRIPTIONS = {d: (d if d.startswith("a ") and "photo" in d else f"a photo of {d}")
                for group in ATTRIBUTES.values() for d in group}
