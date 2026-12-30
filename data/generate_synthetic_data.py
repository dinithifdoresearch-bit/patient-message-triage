"""Generate a fully synthetic patient-portal message dataset.

Every name, phone number, NIC, MRN, email and address is fabricated. No real
patient data is used. Output: data/synthetic/patient_messages.csv with columns
message_id, channel, message, label.

Usage:
    python data/generate_synthetic_data.py --rows 3000 --seed 42
"""
import argparse
import csv
import os
import random

LABELS = ["URGENT_CLINICAL", "CLINICAL_ROUTINE", "PRESCRIPTION", "APPOINTMENT", "BILLING_ADMIN"]
WEIGHTS = [0.16, 0.30, 0.20, 0.19, 0.15]

FIRST = ["Nimal", "Kamala", "Saman", "Amali", "Kasun", "Dilani", "Ruwan", "Sita", "Tharindu",
         "Nadeesha", "Chamara", "Ishara", "Pradeep", "Malini", "Asanka", "Hiruni", "Lahiru", "Fathima",
         "Mohamed", "Priya", "Arjun", "Shalini"]
LAST = ["Perera", "Silva", "Fernando", "Jayasinghe", "Bandara", "Wijesinghe", "Dissanayake",
        "Rathnayake", "Gunawardena", "Herath", "Rajapaksha", "Kumar", "Nazeer", "Mendis"]
ROADS = ["Galle Road", "Temple Lane", "Kandy Road", "Lake Mawatha", "Station Road", "Flower Avenue"]
RELATIONS = ["son", "daughter", "mother", "father", "wife", "husband"]

URGENT = [
    "I have crushing chest pain spreading to my left arm and I am sweating",
    "my {rel} suddenly cannot speak properly and one side of the face is drooping",
    "I am having severe difficulty breathing and my lips look blue",
    "my {rel} had a seizure ten minutes ago and is still very drowsy",
    "there is heavy bleeding from the wound and it will not stop with pressure",
    "my throat is swelling after eating prawns and I can hardly breathe",
    "my baby has a fever of 39.8 and is not feeding and very floppy",
    "I fainted twice today and my heart is racing very fast",
    "sudden worst headache of my life with vomiting and a stiff neck",
    "severe abdominal pain on the right side, I cannot stand up and I am vomiting",
    "my {rel} took too many of the sleeping tablets by accident and is hard to wake",
    "I am 32 weeks pregnant and have heavy bleeding and strong pain",
    "chest tightness and shortness of breath that started an hour ago",
    "my {rel} is confused, very weak and the sugar reading is 35",
    "I was stung by a bee and now my whole face and tongue are swelling",
]
ROUTINE = [
    "I have had a mild dry cough for about a week, no fever",
    "there is an itchy rash on my arms since I started using a new soap",
    "my lower back has been aching after gardening, it is manageable",
    "my home blood pressure readings are around 140 over 90, is that a concern",
    "I feel tired most afternoons and wanted to ask if I should do blood tests",
    "the knee pain from my old injury flares up when I climb stairs",
    "I get mild heartburn after dinner most nights",
    "my {rel} has a runny nose and a slight temperature of 37.6 but is playing normally",
    "I would like advice about improving my sleep, I wake up at 3 am",
    "the stitches from last week look fine but the area is a little itchy",
    "I have occasional dizziness when I stand up quickly",
    "I had a chest cold last week and still have a slight cough, otherwise ok",
    "my eyes are dry and irritated after long hours at the computer",
    "I want to know whether I need a follow up for my thyroid levels",
    "mild ankle swelling in the evenings after standing all day",
]
PRESCRIPTION = [
    "I need a refill of my metformin, I have tablets for three more days",
    "can you renew my blood pressure prescription, the pharmacy says it expired",
    "I lost my prescription for the inhaler, can a new one be issued",
    "the pharmacy did not have my atorvastatin, can you send it to another pharmacy",
    "please send a repeat prescription for my {rel}'s asthma inhaler",
    "my insulin pens are running low and I need a new prescription",
    "is it possible to get a three month supply of my thyroxine",
    "the dose on the prescription label is different from what the doctor said, please check",
    "I need my eye drops prescription renewed before I travel",
    "can I collect my monthly medicines from the clinic pharmacy tomorrow",
    "please refill the cream that was prescribed for my eczema",
    "I would like to switch my prescription to the generic version",
]
APPOINTMENT = [
    "I would like to book an appointment with the cardiology clinic next week",
    "please reschedule my follow up appointment, I am travelling on that day",
    "I need to cancel my appointment for tomorrow morning",
    "what are the clinic hours on Saturdays",
    "can I get an earlier slot for my {rel}'s paediatric review",
    "I missed my appointment yesterday, how do I book a new one",
    "is there a video consultation option instead of coming in",
    "please book a slot for my annual diabetes review",
    "can I move my back pain follow up to the afternoon",
    "I want to see the same doctor as last time for my review",
    "how early should I arrive for the blood test appointment",
    "please confirm my appointment time for next Monday",
]
BILLING = [
    "I was charged twice for my last consultation, please check the invoice",
    "I need a medical certificate for my employer for the days I was sick",
    "can you send a copy of my lab report to my email",
    "my insurance claim was rejected, I need an itemised bill",
    "please update my address in your records",
    "I need my medical records transferred to another hospital",
    "how much does the full health check package cost",
    "can I pay my outstanding bill online",
    "I need a letter confirming my vaccination history for a visa",
    "please correct the spelling of my name on the invoice",
    "the receipt for my {rel}'s visit is missing, can you resend it",
    "do you accept the company insurance scheme for outpatient visits",
]
CORES = {
    "URGENT_CLINICAL": URGENT, "CLINICAL_ROUTINE": ROUTINE, "PRESCRIPTION": PRESCRIPTION,
    "APPOINTMENT": APPOINTMENT, "BILLING_ADMIN": BILLING,
}

OPENERS = ["", "Hi, ", "Hello doctor, ", "Good morning, ", "Dear clinic team, ", "Please help, "]
URGENT_TAILS = ["", " Please call me back as soon as possible.", " What should I do?", " This started suddenly.",
                " I am really scared."]
OTHER_TAILS = ["", " Thank you.", " No rush.", " Please let me know.", " Thanks in advance.",
               " It is not urgent."]
CHANNELS = ["portal", "app", "email", "sms"]


def fake_phone(rng):
    return rng.choice(["07{}{} {}{}{} {}{}{}{}", "+94 7{}{} {}{}{} {}{}{}"]).format(
        *[rng.randint(0, 9) for _ in range(9)]
    )


def fake_pii_sentence(rng):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    options = [
        "My name is {} {}.".format(first, last),
        "This is {} {}, MRN-{}.".format(first, last, rng.randint(100000, 999999)),
        "You can reach me on {}.".format(fake_phone(rng)),
        "My NIC is {}{}V.".format(rng.randint(70, 99), rng.randint(1000000, 9999999)),
        "Email: {}.{}@example.com".format(first.lower(), last.lower()),
        "I live at No. {}, {}.".format(rng.randint(1, 250), rng.choice(ROADS)),
        "DOB {}/{:02d}/{}.".format(rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2015)),
    ]
    return rng.choice(options)


def fake_signoff(rng):
    return rng.choice(["", "", "\nRegards,\n{}".format(rng.choice(FIRST)),
                       "\nThanks,\n{} {}".format(rng.choice(FIRST), rng.choice(LAST))])


def make_message(rng, label):
    core = rng.choice(CORES[label]).format(rel=rng.choice(RELATIONS))
    tail = rng.choice(URGENT_TAILS if label == "URGENT_CLINICAL" else OTHER_TAILS)
    text = rng.choice(OPENERS) + core + "." + tail
    if rng.random() < 0.45:
        pii = fake_pii_sentence(rng)
        text = (pii + " " + text) if rng.random() < 0.5 else (text + " " + pii)
    text += fake_signoff(rng)
    if rng.random() < 0.3:
        text = text.lower()
    return text.strip()


def generate(rows, seed, label_noise):
    rng = random.Random(seed)
    records = []
    for i in range(rows):
        label = rng.choices(LABELS, weights=WEIGHTS, k=1)[0]
        message = make_message(rng, label)
        # A small amount of label noise keeps the task realistic (annotators disagree).
        if rng.random() < label_noise and label != "URGENT_CLINICAL":
            label = rng.choice([l for l in LABELS if l != label and l != "URGENT_CLINICAL"])
        records.append({
            "message_id": "msg-{:05d}".format(i + 1),
            "channel": rng.choice(CHANNELS),
            "message": message,
            "label": label,
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-noise", type=float, default=0.03)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "synthetic", "patient_messages.csv"))
    args = parser.parse_args()

    records = generate(args.rows, args.seed, args.label_noise)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["message_id", "channel", "message", "label"])
        writer.writeheader()
        writer.writerows(records)
    print("Wrote {} rows to {}".format(len(records), args.out))


if __name__ == "__main__":
    main()
