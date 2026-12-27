"""
Makes the three Module 4 documents (made up, for teaching; written like the real ones):
  silver_plan_policy.pdf          the insurance policy wording a member receives
  knee_replacement_guide.pdf      the hospital's patient guide for total knee replacement
  citycare_medicines_guide.pdf    the hospital pharmacy's guide to the medicines around surgery

One section per page, so every chunk keeps its section heading in its metadata.
Run once:  python data/make_documents.py
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak

HERE = os.path.dirname(os.path.abspath(__file__))

POLICY = [
    ("Section 1. About this policy",
     ["CityCare Health Insurance, Silver Plan. Sum insured: Rs. 3,00,000 per policy year for the member.",
      "This policy pays for hospital treatment that is medically necessary, within the limits, waiting periods, "
      "co-payment and exclusions in this document. Read it with your policy schedule.",
      "Cashless treatment is available at network hospitals such as CityCare Hospital. Planned treatment needs "
      "pre-authorization before admission (Section 8)."]),
    ("Section 2. What is covered",
     ["In-patient hospitalisation for at least 24 hours: room, nursing, surgeon and anaesthetist fees, operation "
      "theatre, medicines and consumables used in hospital, and diagnostic tests during the stay.",
      "Pre-hospitalisation expenses for 30 days before admission and post-hospitalisation expenses for 60 days after "
      "discharge, for the same illness.",
      "Joint replacement surgery is covered once the specific waiting period in Section 3 is complete. Implants "
      "are covered up to the sum insured."]),
    ("Section 3. Specific waiting periods",
     ["The following treatments are covered only after 24 months of continuous cover from the first policy start date:",
      "Cataract surgery. Hernia repair. Removal of gall bladder stones. Sinus surgery. Treatment of varicose veins. "
      "Joint replacement surgery of the knee or hip due to degenerative conditions such as osteoarthritis. "
      "Surgery for benign prostate enlargement.",
      "Pre-existing diseases declared at the start of the policy are covered after 36 months of continuous cover. "
      "Accidents are covered from day one."]),
    ("Section 4. Room rent and room category",
     ["Room rent is payable up to Rs. 4,000 per day. This covers the room and nursing charges.",
      "Proportionate deduction: if the member chooses a room with a higher rent than Rs. 4,000 per day, the "
      "insurer pays all room-linked charges (surgeon fees, nursing, operation theatre) in the same proportion as "
      "the eligible rent to the actual rent. Medicines and implants are not reduced.",
      "Example: a room at Rs. 8,000 per day is twice the limit, so room-linked charges are paid at 50%."]),
    ("Section 5. Co-payment (co-pay)",
     ["Co-pay: the member pays 20% of every claim. A co-payment of 20% applies to every admissible claim; the "
      "insurer pays the other 80%, up to the sum insured.",
      "The co-payment is applied after any proportionate deduction for room rent (Section 4).",
      "Amounts that are not admissible (for example the excluded items in Section 7) are paid fully by the member."]),
    ("Section 6. Maternity benefit",
     ["Maternity benefit has a waiting period of 24 months from the first policy start date. Within the waiting "
      "period, delivery expenses are not covered.",
      "After the waiting period, normal delivery is covered up to Rs. 25,000 and caesarean delivery up to "
      "Rs. 40,000, including pre-natal and post-natal care for 30 days.",
      "The waiting period for maternity applies to each insured woman separately and cannot be reduced."]),
    ("Section 7. Exclusions (part 1)",
     ["The policy does not pay for the following. Each exclusion has a code used on claim decisions.",
      "EXCL-01: Cosmetic or plastic surgery unless needed after an accident. EXCL-02: Dental treatment unless "
      "needed after an accident. EXCL-03: Spectacles, contact lenses and hearing aids. "
      "EXCL-04: Treatment for obesity or weight control. EXCL-05: Self-inflicted injury. "
      "EXCL-06: Hazardous sports injuries. EXCL-07: War, terrorism and nuclear risks. "
      "EXCL-08: Non-medical items such as toiletries, diapers and attendant food. "
      "EXCL-09: Rest cures and rehabilitation in a non-medical facility. EXCL-10: Treatment outside India. "
      "EXCL-11: Experimental or unproven treatment. EXCL-12: Alcohol or drug abuse treatment."]),
    ("Section 7. Exclusions (part 2)",
     ["EXCL-13: Infertility and assisted conception. EXCL-14: Sex change treatment. "
      "EXCL-15: Vitamins and tonics unless prescribed during the stay. EXCL-16: Domiciliary (home) treatment "
      "shorter than 3 days. EXCL-17: Charges for robotic assistance in any surgery, including robotic joint "
      "replacement; the surgery itself is paid, the robotic charge is not. EXCL-18: Admission only for tests. "
      "EXCL-19: Out-patient consultations. EXCL-20: Breach of law. EXCL-21: Unrecognised hospitals. "
      "EXCL-22: Refractive error correction below 7.5 dioptres. EXCL-23: Change of gender treatment. "
      "EXCL-24: Charges of a doctor who is a family member."]),
    ("Section 8. Cashless claims and documents",
     ["For planned treatment, the hospital sends a pre-authorization request to the insurer at least 3 days before "
      "admission. The insurer replies within 2 working days with an approval number.",
      "At discharge the hospital sends the final bill; the insurer settles the approved amount directly with the "
      "hospital. The member pays the co-payment and any amount that is not admissible.",
      "Documents: photo ID, policy card, the pre-authorization approval letter, the doctor's admission advice, "
      "and investigation reports."])]

GUIDE = [
    ("Your knee replacement at CityCare",
     ["This guide explains a total knee replacement at CityCare Hospital: what happens before, during and after "
      "the surgery, and how to recover well at home."]),
    ("Section 1. About the surgery",
     ["A total knee replacement replaces the worn surfaces of the knee joint with a metal and plastic implant.",
      "The most common reason is osteoarthritis. Your referral may show the diagnosis code M17.11, which means "
      "primary osteoarthritis of the right knee (M17.12 is the left knee).",
      "The operation takes about 90 minutes under spinal anaesthesia. Most patients walk with a walker the next day."]),
    ("Section 2. Before your surgery",
     ["Stop aspirin and other blood thinners 5 days before surgery, unless your doctor tells you otherwise.",
      "Nothing to eat for 8 hours before surgery; clear water is allowed until 2 hours before.",
      "If you have diabetes, keep your sugar under control; the surgeon may postpone if it is above 200 mg/dL.",
      "What to bring on the day of admission: photo ID, your insurance card, the pre-authorization letter, "
      "a list of your current medicines, your test reports, a walker and loose clothes."]),
    ("Section 3. Your hospital stay",
     ["Most patients stay 3 to 4 days. You are admitted the evening before surgery.",
      "Room tariffs per day at CityCare: general ward Rs. 2,500; semi-private room Rs. 4,000; private room Rs. 7,000. "
      "Check your policy's room-rent limit before you choose a room.",
      "A physiotherapist sees you on the day after surgery and teaches you to walk and climb stairs safely."]),
    ("Section 4. Recovery week by week",
     ["Week 1 to 2: walk with a walker indoors, 4 to 5 times a day; keep the wound dry.",
      "Week 3 to 6: move to a walking stick; physiotherapy two or three times a week.",
      "Week 6 to 12: most people return to normal daily activity and driving after the surgeon's review."]),
    ("Section 5. Exercises at home",
     ["Ankle pumps: 20 times every hour while awake. Quadriceps sets: tighten the thigh muscle for 5 seconds, 10 times.",
      "Knee bends: bend the knee as far as is comfortable, 10 times, three times a day. Aim for 90 degrees by week 6."]),
    ("Section 6. Warning signs - call us at once",
     ["Call the CityCare orthopaedic helpline at once if you have: fever above 38 C; a wound that is hot, more red, "
      "swollen or leaking; pain or swelling in the calf; sudden breathlessness or chest pain.",
      "Some warmth and swelling around the knee is normal for weeks, but it should get less each week, not more."])]

MEDICINES = [
    ("CityCare medicines guide - joint replacement",
     ["This guide from the CityCare pharmacy explains the medicines used around joint replacement surgery."]),
    ("Section 1. Medicines you take home",
     ["Paracetamol 650 mg every 8 hours for pain. Enoxaparin 40 mg injection once a day for 14 days to prevent "
      "blood clots. Pantoprazole 40 mg once a day to protect the stomach. Cefuroxime 500 mg twice a day for 5 days "
      "as the standard antibiotic after surgery.",
      "Take the full course of every medicine unless your doctor stops it."]),
    ("Section 2. Antibiotics and allergies",
     ["Penicillin-class antibiotics (for example amoxicillin) must never be given to a patient with a penicillin allergy.",
      "Cefuroxime is a cephalosporin. A small number of people with a penicillin allergy also react to cephalosporins "
      "(cross-reactivity). For these patients the doctor must decide before the first dose; another antibiotic such as "
      "clindamycin may be chosen.",
      "Always tell the pharmacist about every allergy, even an old one."]),
    ("Section 3. Clot-prevention injections",
     ["Enoxaparin is injected under the skin of the belly once a day at the same time. The nurse teaches you or a "
      "family member before you go home.",
      "Do not take aspirin or ibuprofen with enoxaparin unless the doctor says so: the risk of bleeding goes up."]),
    ("Section 4. Diabetes medicines around surgery",
     ["Metformin is not taken on the morning of surgery and is restarted when you eat normally, usually the next day.",
      "Your blood sugar is checked before and after surgery."])]


def make(name, sections):
    styles = getSampleStyleSheet()
    story = []
    for title, paragraphs in sections:
        story.append(Paragraph(title, styles["Heading2"]))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 6))
        story.append(PageBreak())                    # one section per page
    SimpleDocTemplate(os.path.join(HERE, name), pagesize=A4).build(story)
    print(f"made data/{name}: {len(sections)} pages")


make("silver_plan_policy.pdf", POLICY)
make("knee_replacement_guide.pdf", GUIDE)
make("citycare_medicines_guide.pdf", MEDICINES)
