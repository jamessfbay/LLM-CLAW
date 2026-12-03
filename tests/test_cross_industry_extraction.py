import json

from llm_claw.models import AcquisitionTask, RawSource
from llm_claw.pipeline.extractors import ContentExtractor, EvidenceExtractor
from llm_claw.pipeline.engine import _has_claimed_publisher_rule, _has_decision_passage, _need_is_covered
from llm_claw.publisher_artifacts import assisted_rate_table_passages, is_publisher_artifact, publisher_artifact_kind, publisher_artifact_passage


def test_shared_facility_search_preserves_issuer_conditions():
    for query, title, path, exact, label in (
        ("shared woodworking studios member access orientation booking policy", "Wood Shop Rental",
         "/faqs", "After your first day in the studio, management will either approve future bookings or will require further supervised shop bookings.",
         "facility_access_clause"),
        ("hourly rehearsal room booking rules setup buffer cancellation session turnaround terms", "Rehearsal Room FAQ",
         "/faq", "For cancelations within 24hrs or no shows, your credit card associated with your account will be charged the full fee of your booking.",
         "facility_cancellation_clause"),
        ("hourly recording studio booking rules setup buffer cancellation session turnaround terms", "Recording Studio FAQ",
         "/faq", "All pack-up and cleanup must be completed no later than the booked end time for the rental.",
         "facility_turnover_clause"),
        ("photo studio rental certificate of insurance submission requirement", "Photo Studio Rental Terms",
         "/booking-terms", "Renters must submit a certificate of insurance before their studio booking begins.",
         "facility_insurance_intake_clause"),
        ("podcast studio assisted session minimum duration booking terms", "Podcast Studio Rates",
         "/rates", "Assisted podcast recording sessions have a two-hour booking minimum.", "facility_assisted_session_clause"),
    ):
        header = "Please contact the studio for more information about access and booking."
        unrelated = "Our studios are open every day."
        url = f"https://studio.example{path}"
        kind = publisher_artifact_kind(query)
        assert is_publisher_artifact(kind, url, title, f"{header} {exact}")
        assert not is_publisher_artifact(kind, f"https://studio.example/blog{path}", title, exact)
        assert not publisher_artifact_passage(kind, f"For example, {exact[0].lower()}{exact[1:]}")
        assert publisher_artifact_passage(kind, exact) == label
        task = AcquisitionTask.model_validate({
            "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
            "entity": {"name": title, "metadata": {"topic": title}},
            "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
        })
        source = _source(f"{header}\n\n{unrelated}\n\n{exact}").model_copy(update={"source_url": url, "source_title": title})
        assert exact in [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]


def test_hourly_facility_primary_probes_do_not_treat_either_rule_as_answering_both_queries():
    window = publisher_artifact_kind("hourly room rental terms setup teardown within booking -template -blog")
    cancellation = publisher_artifact_kind("hourly room booking cancellation policy late cancellations refunds -template -blog")
    assert window == "facility_use_window" and cancellation == "facility_cancellation_terms"
    first = "All setup and teardown must be completed within your booking."
    second = "Cancellations within 24 hours will be charged the full fee."
    assert publisher_artifact_passage(window, first) == "facility_turnover_clause"
    assert publisher_artifact_passage(cancellation, second) == "facility_cancellation_clause"
    assert not publisher_artifact_passage(window, second)
    assert not publisher_artifact_passage(cancellation, first)
    assert not is_publisher_artifact(window, "https://studio.example/why-a-membership-beats-hourly-rentals",
                                     "Hourly Studio Membership", first)


def test_staffed_rate_table_reopens_published_booking_minimum_without_crossing_sections():
    query = "hourly podcast studio assisted session minimum duration booking terms"
    kind = publisher_artifact_kind(query)
    title = "Podcast Studio and Event Rentals"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Podcast recording studio operators", "metadata": {"topic": "Podcast recording studio operators"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    rate = "Podcast Studio — audio and video with engineer | $110/hr | $475"
    block = ("2-hour minimum\n\nBoth studios include equipment. An engineer is available on request.\n\n"
             f"Space | Hourly | Half day\n\nPodcast Studio self-run | $65/hr | $275\n\n{rate}")
    raw = f"### Studio rates\n\n{block}\n\n### Private event rentals\n\nSix-hour minimum."
    source = _source(raw).model_copy(update={"source_url": "https://studio.example/rentals", "source_title": title})
    assert assisted_rate_table_passages(raw) == [(block, rate.split(" |")[0])]
    assert _has_decision_passage(kind, raw, query)
    assert block in [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    for rejected in (block.replace("Space |", "### Podcast add-ons\n\nSpace |"),
                     block.replace("with engineer", "with no engineer"),
                     block.replace("with engineer", "with optional engineer"),
                     block.replace("with engineer", "with engineer on request"),
                     block.replace("$110/hr", "—"),
                     block.replace("2-hour minimum", "2-hour minimum for weddings")):
        assert not assisted_rate_table_passages(rejected)
        assert not _has_decision_passage(kind, rejected, query)


def test_hourly_cancellation_extracts_publisher_price_and_keeps_rule_scope():
    query = "voiceover recording studio hourly studio rates cancellation policy"
    kind = publisher_artifact_kind(query)
    rate = "$200/hr voiceover Studio Time + Materials"
    rule = ("Full studio time charges apply to sessions cancelled with less than 24 hours notice. "
            "If we can re-sell your booked time, charges may be waived.")
    package = "Studio charges will be refunded for sessions cancelled with 48 hours of notice."
    raw = f"## Studio Rates\n\n{rate}\n\n## Cancellation policy\n\n{rule}\n\n## Studio packages\n\n### Cancellation\n\n{package}"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Hourly voiceover studios", "metadata": {"topic": "Hourly voiceover studios"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    url = "https://studio.example/rates/"
    title = "Voice Over Studio Rates"
    source = _source(raw).model_copy(update={"source_url": url, "source_title": title})
    assert kind == "facility_hourly_cancellation"
    assert is_publisher_artifact(kind, url, title, raw)
    assert _has_decision_passage(kind, raw, query)
    assert {claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])} == {rule, rate}
    price_only = source.model_copy(update={"text": raw.replace(rule, "")})
    assert {claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [price_only])} == {rate}
    assert not _has_decision_passage(kind, price_only.text, query)
    directed = "Hourly studio charges are in effect during client-directed voicing and pre-production."
    fee = "Sessions canceled or postponed less than 24 hours prior to scheduled time are subject to cancellation fees of $205 per studio hour."
    directed_source = source.model_copy(update={"text": f"{directed}\n\n{fee}"})
    assert {claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [directed_source])} == {directed, fee}
    assert _has_claimed_publisher_rule(kind, [directed, fee], query, "Studio Rates")
    assert not _has_claimed_publisher_rule(kind, [fee], query, "Voice Over Studio Rates")
    assert not _has_claimed_publisher_rule(kind, [rate.replace("voiceover ", ""), fee], query, "Music Studio Rates")


def test_transcript_turnaround_retains_actual_page_rate_basis_and_matching_rush_tier():
    probe = "court reporting deposition transcript standard turnaround rush rates business days surcharge"
    kind = publisher_artifact_kind(probe)
    title = "FAQs — Court Reporting Firm"
    url = "https://reporting.example/faqs"
    standard = "Our standard turnaround time for deposition transcripts is 10 business days."
    basis = "The percentage for rush is added to the standard page rate."
    rush = f"{basis}\n\nNext day: 100%"
    raw = f"{standard}\n\n{rush}\n\nHow do I pay my bill?\n\nSame day: $25 per page."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Court reporting deposition transcript"},
        "data_needed": [probe], "source_policy": {"primary_document_queries": [probe]},
    })
    assert kind == "transcript_delivery_pricing"
    assert is_publisher_artifact(kind, url, title, raw)
    assert not is_publisher_artifact(kind, "https://district.uscourts.gov/rates", title, raw)
    assert not is_publisher_artifact(kind, "https://reporting.example/transcript-pricing-guide.html", title, raw)
    source = _source(raw).model_copy(update={"source_url": url, "source_title": title})
    assert {claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])} == {standard, rush}
    assert _has_claimed_publisher_rule(kind, [standard, rush], probe, title)
    assert not _has_claimed_publisher_rule(kind, [standard, basis, "Next day: 100%"], probe, title)
    assert not _has_claimed_publisher_rule(kind, [standard, rush.replace("standard page rate", "video handling fee")], probe, title)


def test_fabrication_quote_intake_retains_issuer_drawing_revision_clause():
    query = "sheet metal enclosure fabrication RFQ drawing revision material certificate before quotation"
    quote = "An enclosure quotation is built on the drawing and BOM with their revision numbers, sent with quantity per order."
    context = "We can weld doors or manufacture enclosures in a range of sheet metal thicknesses."
    kind = publisher_artifact_kind(query)
    url = "https://maker.example/welded-assemblies/sheet-metal-enclosures/"
    title = "Custom Sheet Metal Enclosures"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Sheet metal enclosure fabricators"},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(f"{context}\n\n{quote}").model_copy(update={"source_url": url, "source_title": title})
    assert kind == "fabrication_quote_intake"
    assert publisher_artifact_kind('"enclosure quotation" drawing BOM revision numbers sheet metal fabricator') == kind
    assert is_publisher_artifact(kind, url, title, context)
    assert not is_publisher_artifact(kind, "https://maker.example/resources/enclosure-rfq", title, context)
    assert publisher_artifact_passage(kind, quote) == "fabrication_quote_revision_rule"
    assert not publisher_artifact_passage(kind, "We review the drawing revision after the quotation for production release.")
    assert not publisher_artifact_passage(kind, "For example, the enclosure quotation is built on drawing revision A.")
    assert quote in [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [source])]


def test_ice_machine_manual_keeps_exact_wrapped_material_rule():
    query = "commercial ice machine model maintenance manual descaler approved cleaner filetype:pdf"
    title = "S Model Owner/Instruction Manual"
    url = "https://makerice.example/asset/?id=manual"
    rule = ("Use only Maker approved Ice Machine Cleaner/\nDescaler and Sanitizer for this application "
            "(Maker Cleaner part number 94-0546-3).")
    scope = "S Model Ice Machines\nInstallation, Operation and Maintenance Manual"
    raw = f"[Page 1]\n{scope}\n\n[Page 2]\nImportant information.\n\n[Page 20]\n{rule}\n\nOther service information."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Commercial ice machine maintenance"}, "data_needed": [query],
        "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(raw).model_copy(update={"source_url": url, "source_title": title, "source_type": "pdf"})
    kind = publisher_artifact_kind(query)
    assert kind == "equipment_service_materials"
    assert is_publisher_artifact(kind, url, title, raw)
    assert not is_publisher_artifact(kind, "https://makerice.example/blog/maintaining-ice-machines", title, raw)
    assert {rule, scope} <= {item.evidence_text for item in EvidenceExtractor().extract_claims(task, [source])}
    branded_rule = ("Use only Maker approved Metal Safe Ice Machine\nDescaler (part number 000000084) "
                    "and Sanitizer (part number 9405653).")
    assert publisher_artifact_passage(kind, branded_rule) == "equipment_model_material_rule"
    assert not publisher_artifact_passage(kind, rule.replace("and Sanitizer", "\n\n[Page 21]\nand Sanitizer"))
    assert not publisher_artifact_passage(kind, rule.replace("Use only", "Consider using"))


def test_translation_manual_retains_copy_and_review_handoff_as_one_exact_excerpt():
    query = "museum translate exhibit labels workflow user guide"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Museum exhibit label translation"}, "data_needed": [query],
        "source_policy": {"primary_document_queries": [query]},
    })
    quote = ("Each translated text block also includes a Copy icon.\n\n"
             "Use it when you need to share a translation with a curator or language reviewer outside the dashboard.")
    source = _source(f"Manage museum object translations.\n\n{quote}").model_copy(update={
        "source_title": "Manage Museum Object Translations", "source_url": "https://maker.example/docs/translations/",
    })
    assert quote in [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [source])]


def test_linen_delivery_terms_retain_the_shortage_action_not_a_general_claim():
    query = "commercial linen laundry pickup delivery counts shortages correction terms of service"
    url = "https://linen.example/terms-of-service/"
    title = "Commercial Laundry Terms of Service"
    quote = "Tell your route driver or our office about shortages as soon as you notice them, and we will correct them on the next route."
    kind = publisher_artifact_kind(query)
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Commercial linen laundry delivery and counts"}, "data_needed": [query],
        "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(f"We provide commercial linen laundry service and delivery.\n\n{quote}").model_copy(update={
        "source_title": title, "source_url": url,
    })
    assert kind == "delivery_count_remedy"
    assert publisher_artifact_passage(kind, quote) == "delivery_shortage_response"
    assert not is_publisher_artifact(kind, "https://linen.example/blog/service-contract-advice", title, quote)
    assert quote in [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [source])]


def test_group_seat_release_search_retains_the_actual_if_then_rule():
    query = 'theatre group sales final count payment "seats will be released" group tickets'
    url = "https://venue.example/group-sales"
    title = "Group Sales | Local Theatre"
    deadline = ("Final count and payment must be made by 5:00 pm on the due date assigned "
                "or the seats will be released to the general public.")
    kind = publisher_artifact_kind(query)
    assert kind == "group_seat_release_terms"
    assert publisher_artifact_passage(kind, deadline) == "group_seat_release_clause"
    assert not publisher_artifact_passage(kind, "Your deposit is due on the listed deadline. Contact the box office for changes.")
    assert is_publisher_artifact(kind, url, title, deadline)
    assert not is_publisher_artifact(kind, "https://vendor.example/blog/advice", title, deadline)
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Theatre group ticket reservations"}, "data_needed": [query],
        "source_policy": {"primary_document_queries": [query]},
    })
    raw = _source(f"Contact the venue box office for group tickets.\n\n{deadline}").model_copy(
        update={"source_url": url, "source_title": title},
    )
    assert deadline in [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [raw])]


def test_municipal_artifact_retains_the_wrapped_decision_rule_not_only_the_heading():
    query = "commercial canopy permit application checklist building municipal permit office"
    url = "https://city.example.gov/code/canopy-permit.pdf"
    gate = ("An application that satisfies the information requirements in the checklist and\n"
            "standard plan shall be deemed complete.")
    correction = ("If an application is deemed incomplete, a written correction notice detailing all\n"
                  "deficiencies shall be sent to the applicant for resubmission.")
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Commercial canopy permit", "metadata": {"topic": "Commercial canopy permit"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    heading = "Commercial canopy permit application checklist and municipal standard plan."
    text = f"{heading}\nCommercial canopy application review.\n{gate}\n{correction}\n{heading}"
    kind = publisher_artifact_kind(query)
    assert is_publisher_artifact(kind, url, heading, text)
    assert not publisher_artifact_passage(kind, heading)
    assert publisher_artifact_passage(kind, gate) == "municipal_completeness_gate"
    assert publisher_artifact_passage(kind, correction) == "municipal_correction_notice"
    source = _source(text).model_copy(update={"source_url": url, "source_title": heading, "source_type": "pdf"})
    evidence = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert evidence[:2] == [gate, correction]


def test_municipal_preflight_keeps_the_condition_and_negation_verbatim():
    query = "carport permit when required exemptions municipal permit office site:.gov"
    url = "https://city.example.gov/building/carport-permit/"
    rule = "A building permit is not required for a detached carport when its size does not exceed the local exemption limit."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Residential carport permitting", "metadata": {"topic": "Residential carport permitting"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    title = "Residential carport permit requirements and application"
    text = f"{title}\n\n{rule}\n\nDownload the carport permit application."
    source = _source(text).model_copy(update={"source_url": url, "source_title": title})
    assert [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])][0] == rule
    addition = "A permit is required to install a roof structure over an existing patio or carport."
    assert publisher_artifact_passage(publisher_artifact_kind(query), addition, query=query) == "municipal_permit_applicability"


def test_municipal_multi_project_table_keeps_the_requested_rule_cell_not_other_projects():
    query = "deck permit when required exemptions municipal permit office site:.gov"
    title = "Do I Need a Permit? (Exemptions)"
    url = "https://city.example.gov/permits/permit-exemptions"
    rule = "A permit is not required for a deck that is 24 inches or less above ground and is not part of a required exit."
    unrelated = "A grading permit is only required if the work is not part of an approved building permit."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Residential deck permitting", "metadata": {"topic": "Residential deck permitting"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    text = f"{title}\n\n| Job | Conditions | Status |\n| Grading | {unrelated} | Yes |\n| Deck | {rule} | Depends |"
    kind = publisher_artifact_kind(query)
    assert publisher_artifact_passage(kind, unrelated, query=query) == ""
    source = _source(text).model_copy(update={"source_url": url, "source_title": title})
    evidence = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert evidence[0] == rule
    assert all(unrelated not in excerpt for excerpt in evidence)


def test_repair_diagnostic_terms_keep_both_branches_from_the_shop_policy():
    query = "instrument repair intake diagnostic fee deposit credit service policy"
    title = "Musical Instrument Repair Shop Policies"
    rule = "If you approve the instrument repair, the diagnostic deposit is deducted from the final repair bill."
    decline = "If you decline the instrument repair, the diagnostic deposit is retained as a bench fee."
    header = "Please contact our instrument repair shop for appointment times and a diagnostic fee estimate."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Musical instrument repair", "metadata": {"topic": "Musical instrument repair"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    kind = publisher_artifact_kind(query)
    assert kind == "repair_diagnostic_terms"
    assert not publisher_artifact_passage(kind, header)
    assert not publisher_artifact_passage(kind, rule.replace("is deducted", "is not deducted"))
    assert not is_publisher_artifact(kind, "https://staff.example/blog/repair-policies", title, rule)
    source = _source(f"{header}\n\n{rule}\n\n{decline}").model_copy(update={
        "source_url": "https://shop.example/repair-policies", "source_title": title,
    })
    assert [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])][:2] == [rule, decline]


def test_documented_decision_artifacts_retain_a_constraint_not_just_the_topic():
    cases = [
        ("aquarium maintenance measured readings per tank targets out of range flags",
         "Aquarium Maintenance Software", "https://vendor.example/aquarium-maintenance",
         "Water parameter testing records values against per-tank targets and flags out-of-range measurements.",
         "Aquarium maintenance software has target readings but no alerts on out-of-range measurements."),
        ("stage costume rental return inspection deposit deductions damage operator terms",
         "Stage Costume Rental Terms", "https://renter.example/costume-rental-terms",
         "The costume rental deposit is not charged unless an item is damaged or lost\nor the renter applies the deposit to the final bill.",
         "Check the costume return instructions to see how your deposit is handled."),
    ]
    for query, title, url, exact, partial in cases:
        kind = publisher_artifact_kind(query)
        assert is_publisher_artifact(kind, url, title, exact)
        assert publisher_artifact_passage(kind, exact)
        assert not publisher_artifact_passage(kind, partial)
        task = AcquisitionTask.model_validate({
            "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
            "entity": {"name": title, "metadata": {"topic": title}},
            "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
        })
        source = _source(f"{title}\n\n{partial}\n\n{exact}").model_copy(update={"source_url": url, "source_title": title})
        assert EvidenceExtractor().extract_claims(task, [source])[0].evidence_text == exact


def test_rental_deposit_clause_requires_an_actual_page_continuation_not_a_heading():
    query = "theatre costume rental return inspection deposit deductions damage operator terms"
    title = "Theatre Costume Rental Terms"
    lead = "A costume deposit is not charged unless a piece is damaged or you ask us to apply it to"
    tail = "your rental fee."
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": title, "metadata": {"topic": title}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    base = _source("").model_copy(update={"source_type": "pdf", "source_title": title,
                                          "source_url": "https://operator.example/costume-rental-terms.pdf"})
    def extract(continuation):
        source = base.model_copy(update={"text": f"[Page 1]\n{title}\n{lead}\n\n[Page 2]\n{continuation}"})
        return [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert extract(tail)[0] == f"{lead} {tail}"
    assert all(f"{lead} " not in item for item in extract("Deposit Tiers. Fees vary with item count."))
    same_page = base.model_copy(update={"text": f"[Page 1]\n{title}\n{lead}\n\nyour\n \nrental\nfee."})
    assert EvidenceExtractor().extract_claims(task, [same_page])[0].evidence_text == f"{lead} {tail}"


def test_fictional_composite_disclosure_excludes_simulated_results_from_commercial_evidence():
    query = "ceramic plant tooling queues press and kiln scheduling"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Ceramic plant scheduling", "metadata": {"topic": "Ceramic plant scheduling"}},
        "data_needed": [query],
    })
    disclosure = "This guide follows a fictional composite company, and all names and figures are illustrative."
    figures = "Operators reported that press tooling conflicts lost 45 minutes per shift while the kiln was scheduled."
    source = _source(f"{figures}\n\n{disclosure}").model_copy(update={"source_url": "https://vendor.example/scheduling"})
    assert [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])] == [disclosure]
    unrelated = source.model_copy(update={"text": figures + "\n\nOur guide includes photos and workflow recommendations."})
    assert figures in [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [unrelated])]


def test_quote_evidence_keeps_the_preparation_rate_row_not_the_routine_service_rate():
    title = "Archival Digitization and Document Scanning Price List"
    query = "archival digitization preparation charges price list manual handling"
    url = "https://scanner.example/archival-digitization-pricelist"
    row = "| Pre-Scanning Preparation Cost per 1000 pages (if required) | 17.50 | 15.00 |"
    kind = publisher_artifact_kind(query)
    assert kind == "service_prep_pricing"
    assert is_publisher_artifact(kind, url, title, row)
    assert not is_publisher_artifact(kind, "https://scanner.example/blog/archival-digitization-pricelist", title, row)
    assert not is_publisher_artifact(kind, "https://directory.example/bpo/document-scanning/pricing", title, row)
    assert not publisher_artifact_passage(kind, "Routine document scanning: $1 per page.")
    assert publisher_artifact_passage(kind, row) == "service_preparation_charge"
    assert publisher_artifact_kind('document scanning "document preparation" "per hour" price list') == kind
    assert publisher_artifact_kind('powder coating preparation charges "included" pricing terms') == kind
    assert publisher_artifact_passage(kind, "Document Preparation $60 per hour") == "service_preparation_charge"
    assert publisher_artifact_passage(kind, "Staple removal: $0.10 each") == "service_preparation_charge"
    assert not publisher_artifact_passage(kind, "Document Preparation Fee $0.00 per hour (included in the base rate).")
    assert not publisher_artifact_passage(kind, "Standard scanning $0.08 per sheet\nStaple removal available on request")
    assert publisher_artifact_passage(kind, "Our prices include shot blasting and surface preparation as standard.") == "service_preparation_included"
    assert not publisher_artifact_passage(kind, "Standard prices typically include shot blasting and surface preparation.")
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Archival digitization and document scanning", "metadata": {"topic": title}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(f"{title}\n\nRoutine document scanning: $1 per page.\n\n{row}").model_copy(
        update={"source_title": title, "source_url": url},
    )
    assert EvidenceExtractor().extract_claims(task, [source])[0].evidence_text == row
    contract_text = ("The contractor shall provide document scanning services as described in the proposal.\n"
                     "Standard scanning $0.08 per sheet\nStaple removal: $0.10 each\n"
                     "Pricing is based on estimated project volume and subject to review if the scope changes materially.")
    contract = source.model_copy(update={"source_title": "Signed Document Scanning Contract", "text": contract_text})
    passages = {claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [contract])}
    assert "Staple removal: $0.10 each" in passages
    assert "The contractor shall provide document scanning services as described in the proposal." in passages


def test_garment_quote_highlights_both_included_and_extra_work_not_faq_questions():
    query = 'wedding dress preservation "additional charges" beading flat rate FAQ'
    kind = publisher_artifact_kind(query)
    assert kind == "garment_preservation_pricing"
    url = "https://care.example/wedding-gown-preservation/order-form"
    title = "Wedding Gown Preservation Order Form"
    question = "Are there additional charges for beading or embellishments?"
    included = "Minor repairs and stain treatment are included in the base service."
    extra = "Heavy beading can cost more."
    assert not publisher_artifact_passage(kind, question)
    assert publisher_artifact_passage(kind, included) == "garment_preservation_included"
    assert publisher_artifact_passage(kind, extra) == "garment_preservation_extra"
    assert is_publisher_artifact(kind, url, title, extra)
    assert not is_publisher_artifact(kind, url, "Wedding Gown Preservation Cost Guide", extra)
    assert not is_publisher_artifact(kind, "https://magazine.example/2026/10/how-to-preserve-keepsakes", title, extra)
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Wedding Gown Preservation", "metadata": {"topic": title}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(f"{title}\n\n{question}\n\n{included}\n\n{extra}").model_copy(
        update={"source_title": title, "source_url": url},
    )
    passages = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert passages[:2] == [included, extra]


def test_proof_sequence_and_makeup_policy_keep_applicable_lines_not_general_offers():
    inputs = [
        ('custom woven label "digital proof" approval before production order process',
         "Custom Woven Labels Order Process", "https://maker.example/product/woven-labels",
         "You can approve your digital proof or make changes before full production.",
         "After production begins, you can approve your digital proof.", "production_proof_release_sequence"),
        ('swim schools "makeup lessons" eligibility advance notice expiration policy',
         "Our Swim School FAQ", "https://school.example/swim-school/faq",
         "Makeup lessons expire 45 days after issue and cannot be reissued for missed make-ups.",
         "Do makeup lessons expire 45 days after issue?", "class_makeup_eligibility_rule"),
    ]
    for query, title, url, rule, distractor, label in inputs:
        kind = publisher_artifact_kind(query)
        assert is_publisher_artifact(kind, url, title, rule)
        assert publisher_artifact_passage(kind, rule) == label
        assert not publisher_artifact_passage(kind, distractor)
        task = AcquisitionTask.model_validate({
            "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
            "entity": {"name": title, "metadata": {"topic": title}},
            "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
        })
        source = _source(f"{title}\n\n{distractor}\n\n{rule}").model_copy(
            update={"source_title": title, "source_url": url},
        )
        assert EvidenceExtractor().extract_claims(task, [source])[0].evidence_text == rule
    assert not is_publisher_artifact("class_makeup_eligibility", "https://publisher.example/education/makeup-faq", "Swim School Policy FAQ", inputs[1][3])


def test_installation_release_reads_a_later_pdf_section_without_quoting_another_trade():
    query = 'playground surfacing installation site conditions specifications "do not proceed" filetype:pdf'
    kind = publisher_artifact_kind(query)
    assert kind == "installation_site_release"
    url = "https://city.gov/DocumentCenter/View/project-specifications.pdf"
    title = "City bid specifications"
    correct = "Verify that substrate conditions are suitable for installation of the playground surfacing system."
    gate = "Do not proceed with installation until unsuitable conditions are corrected."
    wrong = "Verify that substrate conditions are suitable for installation of parking lot pavement."
    assert publisher_artifact_passage(kind, f"{correct} {gate}", query=query) == "installation_site_release_clause"
    assert not publisher_artifact_passage(kind, f"{wrong} {gate}", query=query)
    assert not publisher_artifact_passage(kind, f"[Page 9]\n{correct}\n[Page 10]\n{gate}", query=query)
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Playground surfacing", "metadata": {"topic": "Commercial Playground Surfacing Installers"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    text = f"[Page 1]\n{wrong} {gate}\n\n" + "This project handbook also covers routine maintenance records. " * 2000
    text += f"\n[Page 99]\n{correct}\n{gate}"
    source = _source(text).model_copy(update={"source_url": url, "source_title": title, "source_type": "official_pdf"})
    phrases = [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [source])]
    assert phrases[0] == f"{correct} {gate}"
    terse = ("Test for moisture content by the method recommended in writing by the terrazzo manufacturer. "
             "Proceed with installation only after substrates pass testing.")
    floor_query = 'terrazzo flooring installation site conditions specifications "do not proceed" filetype:pdf'
    assert publisher_artifact_passage(kind, terse, query=floor_query) == "installation_site_release_clause"
    assert not publisher_artifact_passage(kind, terse.replace("terrazzo", "vinyl"), query=floor_query)


def test_completed_project_query_keeps_the_actual_repair_decision_not_the_service_pitch():
    query = "industrial mixer inspection rebuild quote completed project operator case study"
    title = "Inspection and rebuild of one mixing unit"
    url = "https://operator.example/resources/case-studies/industrial-mixer-rebuild/"
    quote = ("Our technicians inspected the client's industrial mixer after disassembly and documented the worn components. "
             "The client reviewed the inspection report and moved forward with the rebuild.")
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Industrial mixer rebuild", "metadata": {"topic": "Industrial mixer rebuild"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    kind = publisher_artifact_kind(query)
    assert is_publisher_artifact(kind, url, title, "")
    assert not is_publisher_artifact(kind, "https://operator.example/services/mixer-rebuild/", title, "")
    assert not is_publisher_artifact(kind, url, "Sample case study template", "")
    generic_pitch = "Our mixer rebuild service can help you find the best solution. Request an estimate for your project."
    assert not publisher_artifact_passage(kind, generic_pitch)
    assert publisher_artifact_passage(kind, quote) == "operator_recorded_case"
    source = _source(f"{generic_pitch}\n\n{quote}").model_copy(update={"source_url": url, "source_title": title})
    evidence = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert evidence[0] == quote


def test_reopen_locator_keeps_exact_fresh_passage_but_not_a_superseded_quote():
    url = "https://issuer.example/reports/approval.pdf"
    old = "If costs exceed the approved budget, a written amendment is needed before payment."
    fresh = old.replace("a written", "a\nwritten")
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Broadband grants", "metadata": {"topic": "Broadband grants"}},
        "data_needed": ["budget approval and reimbursement"],
        "source_policy": {"reopen_document_urls": [url], "reopen_document_quotes": {url: old}},
    })
    page = _source("Page header unrelated to the old citation.\n" * 140 + fresh).model_copy(
        update={"source_url": url, "source_title": "Approval PDF", "metadata": {"reopen_document": True}},
    )
    extracted = ContentExtractor().extract_text(task, [page])
    assert extracted == [page]
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, extracted)]
    assert excerpts[0] == fresh and excerpts[0] in page.text and len(excerpts) <= 4
    changed = page.model_copy(update={"text": page.text.replace("is needed", "is not needed")})
    wrong_url = page.model_copy(update={"source_url": "https://other.example/reports/approval.pdf"})
    assert not ContentExtractor().extract_text(task, [changed, wrong_url])


def test_first_party_rule_clause_survives_a_long_procedures_page() -> None:
    manual = "grant reimbursement approved budget before approving payment official procedures"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Grant reimbursement payment approval"},
        "data_needed": [manual, "grant reimbursement budget accounting controls software"],
        "source_policy": {"primary_document_queries": [manual]},
    })
    rule = "Program managers must review each reimbursement against the approved grant budget before approving payment."
    source = _source("\n\n".join([
        "Overview of our official grant reimbursement and budget approval procedures manual.",
        "Grant reimbursement budget accounting and payment approval controls are described in later sections.",
        "Results and external guides for grant reimbursement and financial approvals across programs.",
        "For example, a sample policy template could require approval before grant reimbursement.",
        "Contact the program office for general information about the grant budget and its reimbursement plan.",
        rule,
    ]))
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert rule in excerpts and len(excerpts) <= 4


def test_supplier_requirements_keep_one_contiguous_pdf_clause_across_wrapped_lines():
    query = "supplier quality requirements material test report specification revision heat batch lot number purchase order clauses"
    kind = publisher_artifact_kind(query)
    assert kind == "purchase_quality_requirements"
    title, url = "Supplier Quality Requirements", "https://manufacturer.example/SupplierQualityRequirements.pdf"
    rule = ("For raw material shipments,\nphysical test reports shall be supplied\nwith each shipment and include the material specification\n"
            "and revision,\nthe results of the purchase order tests,\nand the certified mill heat number.")
    assert is_publisher_artifact(kind, url, title, "Purchase requirements")
    assert not is_publisher_artifact(kind, "https://consultant.example/articles/supplier-quality", title, rule)
    assert not is_publisher_artifact(kind, "https://consultant.example/files/supplier-quality.pdf", f"Sample {title}", rule)
    assert not publisher_artifact_passage(kind, rule.replace("shall", "may"))
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Material receiving"}, "data_needed": [query],
        "source_policy": {"primary_document_queries": [query]},
    })
    filler = "Purchase order requirements and material specification revisions are tracked in our supplier program."
    page = _source(f"{filler}\n\n{rule}\n\n{filler}").model_copy(update={"source_url": url, "source_title": title})
    excerpts = [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [page])]
    assert len(excerpts) <= 4
    assert any(excerpt in rule and excerpt in page.text and publisher_artifact_passage(kind, excerpt) == "purchase_lot_traceability"
               and "certified mill heat number." in excerpt for excerpt in excerpts)


def test_shipment_claim_extracts_the_contract_clause_and_its_publisher_context():
    query = "hardware export shipment sales terms quality claims buyer seller notice destination port -template -guide"
    kind = publisher_artifact_kind(query)
    assert kind == "shipment_claim_terms"
    title, url = "Hardware Shipment Terms", "https://seller.example/sourcing-terms.pdf"
    clause = ("When a shipment is delivered,\nthe receiving location shall record the deviation in quality versus the approved pre-shipment\n"
              "sample, after which Buyer reserves the right to\nclaim a price allowance or\nreject the affected cargo under the sales contract.")
    seller = "Seller shall reimburse Buyer for the documented quality deviation under the export shipment contract."
    assert not is_publisher_artifact(kind, "https://seller.example/blog/shipment-terms", title, clause)
    assert not is_publisher_artifact(kind, "https://seller.example/sales-contract", "Draft shipment terms", clause)
    assert publisher_artifact_passage(kind, clause) == "shipment_claim_baseline"
    assert not publisher_artifact_passage(kind, clause.replace("affected cargo", "affected retail orders"))
    assert publisher_artifact_passage(kind, seller) == "shipment_contract_parties"
    task = AcquisitionTask.model_validate({"task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Hardware importers"}, "data_needed": [query], "source_policy": {"primary_document_queries": [query]}})
    page = _source(f"{title}\n\n{clause}\n\n{seller}").model_copy(update={"source_url": url, "source_title": title})
    excerpts = [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [page])]
    assert len(excerpts) <= 4 and seller in excerpts
    assert any("claim a price allowance" in excerpt and excerpt in clause for excerpt in excerpts)


def test_buyer_change_approval_does_not_discard_the_authority_at_a_pdf_wrap():
    query = "purchase order terms parts substitution prior written buyer approval before shipment"
    kind = publisher_artifact_kind(query)
    assert kind == "buyer_change_approval_terms"
    url = "https://manufacturer.example/purchase-order-terms.pdf"
    title = "Purchase Order Terms for Suppliers"
    rule = "No substitution of one of the parts\non the approved product list\nmay be made without prior\nwritten approval of Buyer."
    assert is_publisher_artifact(kind, url, title, "")
    assert not is_publisher_artifact(kind, "https://consultant.example/resources/purchase-order-terms", title, rule)
    assert not publisher_artifact_passage(kind, rule.replace("of Buyer", "of Supplier"))
    task = AcquisitionTask.model_validate({"task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Industrial suppliers"}, "data_needed": [query], "source_policy": {"primary_document_queries": [query]}})
    page = _source(f"{title}\n\n{rule}\n\nContact procurement for information.").model_copy(update={"source_url": url, "source_title": title})
    excerpts = [item.evidence_text for item in EvidenceExtractor().extract_claims(task, [page])]
    assert rule in excerpts and len(excerpts) <= 4


def test_commercial_setup_instructions_displace_feature_marketing_for_requested_interface() -> None:
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Live pitch correction"},
        "data_needed": ["live pitch correction virtual microphone streaming app setup"],
    })
    instruction = "Set TuneKit Virtual Mic as your input device in the app's audio settings, and the tuning effect applies to its voice chat."
    unrelated_instruction = "Select your CSV export format, then the app sends the file to your dashboard."
    source = _source("\n\n".join([
        "Live pitch correction with a virtual microphone for streaming app setup.",
        "The premium app supports streaming and live pitch correction with a virtual microphone.",
        "See our live pitch correction and virtual microphone streaming app setup overview.",
        "Our FAQ answers all live pitch correction, streaming and virtual microphone setup questions.",
        instruction,
        unrelated_instruction,
    ]))

    receipts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]

    assert instruction in receipts[:3]
    assert unrelated_instruction not in receipts


def test_marked_document_query_retains_actual_feature_from_multi_topic_faq() -> None:
    capability_query = "self storage operators delinquency late notice auction software features documentation"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Self storage operators", "metadata": {"topic": "self storage operators / delinquency / dynamic pricing"}},
        "data_needed": [capability_query, "self storage dynamic pricing, checkout and lease templates"],
        "source_policy": {"primary_document_queries": [capability_query]},
    })
    notice = "Late notices go out on the configured schedule for overdue accounts."
    auction = "Auction prep workflows push to the field team when lien requirements are met."
    source = _source("\n\n".join([
        "Self storage operators use the dashboard for checkout, dynamic pricing and multiple sites.",
        "Self storage software includes checkout and dynamic pricing tools.",
        "Read our self storage legal FAQ: does the software send every late notice before auction?",
        "Self storage software with rate calculators lets owners compare multiple sites.",
        "For example, a late notice may be sent to a storage tenant before auction.",
        notice + " " + auction,
        "We plan to add additional auction and late notice reports in the future.",
    ]))
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert excerpts[0] == notice + " " + auction
    assert len(excerpts) <= 4


def test_unmarked_help_article_preserves_a_scoped_procedure_for_one_of_several_jobs() -> None:
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "A tool for music schools to schedule make-up lessons, track instrument loans, and reconcile tuition payments."},
        "data_needed": ["music schools reconcile tuition payments help center", "instrument loans tracking music schools",
                        "schedule make-up lessons music schools software"],
        "source_policy": {"primary_document_queries": ["music schools reconcile tuition payments help center"]},
    })
    procedure = "Select the checkbox and the student will be owed one makeup for this missed lesson."
    source = _source("\n\n".join([
        "Music schools: scheduling make-up lessons, instrument loans and tuition payments.",
        "Help center: music school software for scheduling make-up lessons.",
        "Browse topics: scheduling, student records, lessons, payments and inventory.",
        "Select the unrelated payment checkbox; an invoice will be credited.",
        procedure,
    ])).model_copy(update={"source_url": "https://vendor.example/help/grant-makeup-lesson"})
    receipts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert procedure in receipts[:2]
    assert len(receipts) <= 4


def test_supply_timing_query_keeps_the_job_record_passage_ahead_of_generic_schedule_copy():
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "Bicycle repair scheduling"},
        "data_needed": ["bike shop waiting on parts ETA job card scheduling docs"],
    })
    record = "Recording the replacement part puts its expected arrival date on the job card for the mechanic."
    source = _source("\n\n".join([
        "Bike shop scheduling for jobs with tickets that are waiting on parts.",
        "Track any bike shop job card and manage the scheduling queue today.",
        "Our bike shop product supports job card scheduling and team views.",
        "Read the shop's scheduling help for setup and job card examples.",
        record,
    ]))

    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]

    assert record in excerpts[:3]


def test_marked_exception_query_preserves_original_rule_without_screenshot_markup() -> None:
    active = "school photography roster CSV match photos QR tagging help center"
    exceptions = "school photography student data export incorrect missing assignment fix manual tagging help"
    task = AcquisitionTask.model_validate({
        "task_type": "commercial_discovery_research", "domain": "commercial_discovery",
        "entity": {"name": "School photography", "metadata": {"topic": "school photography companies / roster photo matching"}},
        "data_needed": [active, exceptions, "school photography roster photo export spreadsheet"],
        "source_policy": {"primary_document_queries": [active, exceptions]},
    })
    exception = "When a student is missing required photo assignments, the incomplete record is flagged in the export preview."
    source = _source("\n\n".join([
        "School photography student data export incorrect missing assignment fix manual tagging help overview.",
        "School photography software generates a roster CSV and manages photo tagging for production.",
        "![School photography student data export screenshot](https://example.com/assets/missing-assignment.png) " + exception,
        "Read the school photography software student data export guide and product feature overview.",
    ]))
    snippets = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert snippets[0] == exception and all("![" not in snippet for snippet in snippets)


def _source(text: str) -> RawSource:
    return RawSource(
        source_url="https://agency.gov/alert",
        source_title="Official alert",
        source_type="official_html",
        content_hash="hash",
        text=text,
    )


def test_document_notification_exception_keeps_the_named_status_market_limit_as_a_separate_quote():
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Kitchen equipment repair claims"},
        "data_needed": ["kitchen equipment repair warranty claim notification rejection status manual"],
    })
    source = _source("\n".join([
        "Warranty Claim Status Definitions",
        "• Denied – Claim has been reviewed and denied for payment.",
        "• Denied By Manufacturer – (not currently used in the United States)",
        "• Approved by Hub – (not currently used in Japan)",
        "A notification email with the current status is sent to the creator of the claim,",
        "except for the following statuses: Pending for Information – Internal, Denied",
        "by Manufacturer, and Processed for Payment.",
        "More about the claims system and notifications.",
    ])).model_copy(update={"source_url": "https://issuer.example/service/warranty/claims-manual.pdf"})
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert "Denied\nby Manufacturer" in excerpts[0]
    assert excerpts[1] == "• Denied By Manufacturer – (not currently used in the United States)"
    assert all(excerpt in source.text for excerpt in excerpts)
    assert len(excerpts) <= 4


def test_commercial_policy_query_keeps_the_operating_condition_ahead_of_generic_buylist_text():
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Trading card intake", "metadata": {"topic": "trading card intake"}},
        "data_needed": ["trading card store buylist trade-in policy cash offer inventory limits",
                        "trading card store buylist cash store credit offer inventory CSV documentation"],
    })
    policy = "For a card already in stock, we may lower the cash offer based on the available inventory."
    source = _source("\n\n".join([
        "Trading card store buylist trade-in policy explains the store's cash and store credit offers.",
        "See trading card store buylist CSV documentation for cards and our trade-in and inventory updates.",
        "For example, a buylist may cap card purchases when inventory is too high, affecting store credit.",
        policy,
    ]))
    snippets = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert policy in snippets[0] and len(snippets) <= 4


def test_weather_handbook_reserves_the_fee_decision_even_with_pdf_line_breaks():
    query = "farmers market inclement weather closure organizer cancellation vendor fees refund policy terms and conditions"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Farmers market operators", "metadata": {"topic": "Farmers market operators"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    actual = "The director will decide if a vendor booth fee refund is appropriate if the market\nis closed due to weather."
    original = _source("\n\n".join([
        "Farmers Market Vendor Handbook and inclement weather vendor fees.",
        "This guide explains market day hours and general procedures for vendors.",
        actual,
    ])).model_copy(update={"source_url": "https://market.example/farmers-market-handbook.pdf", "source_title": "Vendor Handbook"})
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [original])]
    assert actual in excerpts[:2] and len(excerpts) <= 4


def test_official_accessibility_page_reserves_actual_counting_scope_over_generic_background():
    query = "accessible parking spaces separate each parking facility official accessibility standard site:ada.gov"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Parking facility accessibility", "metadata": {"topic": "Parking facility accessibility"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    rule = "The required number of accessible spaces must be calculated separately for each parking facility."
    source = _source("\n\n".join([
        "An overview of accessibility standards and accessible parking spaces at a government facility.",
        "Read the guidance for accessible parking spaces and contact our team for more information.",
        rule,
    ])).model_copy(update={"source_url": "https://www.ada.gov/topics/parking/", "source_title": "Accessible Parking Spaces"})
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert rule in excerpts[:2] and len(excerpts) <= 4


def test_service_rate_artifact_retains_scope_and_actual_fee_rows_not_just_topics():
    query = "court reporting deposition rate sheet appearance fee per page expedited transcript"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Court reporting services", "metadata": {"topic": "Court reporting services"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    scope = "Deposition page rates:"
    expedited = "Next-Day – add 100% of the base rate."
    attendance = "Court reporter appearance fee is $300 for the first four hours."
    original = _source("\n\n".join([
        "Our deposition services include court reporting and transcript support throughout the state.",
        scope, "Original transcript: $5.00 per page for the certified copy.", attendance, expedited,
        "Contact us to learn more about court reporting deposition appearance fees and expedited transcript rates.",
    ])).model_copy(update={"source_url": "https://reporter.example/rates", "source_title": "Court Reporting Rates"})
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [original])]
    assert scope in excerpts[:3] and attendance in excerpts[:3] and expedited in excerpts[:3]
    assert len(excerpts) <= 4


def test_site_scope_document_preserves_the_original_access_and_quote_rule():
    query = "commercial exhaust cleaning service terms site access scope changes additional charges quote"
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Commercial exhaust cleaning", "metadata": {"topic": "Commercial exhaust cleaning"}},
        "data_needed": [query, "commercial exhaust cleaning site inspection estimate scope exclusions quote software documentation"],
        "source_policy": {"primary_document_queries": [query]},
    })
    policy = "If roof or duct access is restricted on site, we will provide a separate estimate for additional work and obtain approval before proceeding."
    page = _source("\n\n".join([
        "Our commercial exhaust cleaning service terms cover site access, scope changes and additional quote charges.",
        "Read our full commercial exhaust cleaning service guide for access and inspection documentation.",
        "See the commercial exhaust cleaning site inspection estimate form and scope exclusions.",
        "Request our full commercial exhaust cleaning quote by entering your access and inspection requirements.",
        policy,
    ])).model_copy(update={"source_url": "https://hood-contractor.example/terms/"})
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [page])]
    assert policy in excerpts[:2] and len(excerpts) <= 4


def test_extracts_cve_identifiers_without_literal_identifier_word() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "cybersecurity",
            "entity": {"name": "CISA KEV update"},
            "data_needed": ["CVE identifiers"],
        }
    )
    source = _source(
        "CISA added three vulnerabilities to the catalog. "
        "The additions are CVE-2025-31200, CVE-2025-31201, and CVE-2025-24054."
    )

    claims = EvidenceExtractor().extract_claims(task, [source])

    assert len(claims) == 1
    assert "CVE-2025-31200" in claims[0].evidence_text
    assert claims[0].text == claims[0].evidence_text


def test_prefers_substantive_evidence_over_government_header_boilerplate() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "healthcare",
            "entity": {"name": "H3 ankle replacement"},
            "data_needed": ["device failure risk", "effective date"],
        }
    )
    source = _source(
        "An official website of the United States government. "
        "Date Issued: June 3, 2026. "
        "The FDA identified an elevated long-term risk of device failure and revision surgery."
    )

    claims = EvidenceExtractor().extract_claims(task, [source])

    assert len(claims) == 2
    assert any("elevated long-term risk" in claim.evidence_text for claim in claims)
    assert any("June 3, 2026" in claim.evidence_text for claim in claims)
    assert all("official website" not in claim.evidence_text.lower() for claim in claims)


def test_missing_data_coverage_handles_identifiers_and_word_variants() -> None:
    evidence = "CVE-2025-31200 requires agencies to remediate identified vulnerabilities."

    assert _need_is_covered("CVE identifiers", evidence)
    assert _need_is_covered("remediation requirement", evidence)
    assert _need_is_covered("effective date", "Washington D.C., July 7, 2026")


def test_extracts_publication_date_as_effective_date_evidence() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "financial_services",
            "entity": {"name": "Retail Fraud Working Group"},
            "data_needed": ["effective date"],
        }
    )
    source = _source("Washington D.C., July 7, 2026 — The SEC announced a new working group.")

    claims = EvidenceExtractor().extract_claims(task, [source])

    assert len(claims) == 1
    assert "July 7, 2026" in claims[0].evidence_text


def test_extracts_changed_usgs_geojson_events_as_structured_evidence() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "emergency_management",
            "entity": {
                "name": "USGS earthquake feed",
                "metadata": {"changed_record_ids": ["us-test-1"]},
            },
            "data_needed": [
                "USGS event ID",
                "magnitude",
                "event time",
                "updated time",
                "place",
                "coordinates and depth",
                "review status",
                "alert or tsunami indicator",
                "official source citation",
            ],
        }
    )
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "us-test-1",
                "properties": {
                    "type": "earthquake",
                    "mag": 4.3,
                    "place": "8 km ESE of Cloverdale, CA",
                    "time": 1785292806730,
                    "updated": 1785295898564,
                    "status": "reviewed",
                    "alert": "green",
                    "tsunami": 0,
                    "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us-test-1",
                },
                "geometry": {"type": "Point", "coordinates": [-122.93, 38.77, 5.53]},
            },
            {
                "type": "Feature",
                "id": "unchanged-event",
                "properties": {"type": "earthquake", "mag": 1.0},
                "geometry": {"type": "Point", "coordinates": [-120, 37, 2]},
            },
        ],
    }
    source = RawSource(
        source_url="https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson",
        source_title="USGS All Earthquakes, Past Hour",
        source_type="government_api",
        content_hash="hash",
        text=json.dumps(payload),
        metadata={"content_type": "application/geo+json"},
    )

    claims = EvidenceExtractor().extract_claims(task, [source])

    assert len(claims) == 1
    assert "USGS event ID us-test-1" in claims[0].text
    assert "magnitude 4.3" in claims[0].text
    assert "review status reviewed" in claims[0].text
    assert "Official source citation" in claims[0].text
    assert "unchanged-event" not in claims[0].text
    for need in task.data_needed:
        assert _need_is_covered(need, claims[0].text)


def test_usgs_removed_event_does_not_reuse_unrelated_current_events() -> None:
    task = AcquisitionTask.model_validate(
        {
            "domain": "emergency_management",
            "entity": {
                "name": "USGS earthquake feed",
                "metadata": {
                    "changed_record_ids": [],
                    "removed_record_ids": ["removed-event"],
                },
            },
            "data_needed": ["USGS event ID", "magnitude", "official source citation"],
        }
    )
    payload = {
        "type": "FeatureCollection",
        "metadata": {"generated": 1785295969000},
        "features": [
            {
                "type": "Feature",
                "id": "current-event",
                "properties": {"type": "earthquake", "mag": 2.0},
                "geometry": {"type": "Point", "coordinates": [-120, 37, 2]},
            }
        ],
    }
    source = RawSource(
        source_url="https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson",
        source_title="USGS All Earthquakes, Past Hour",
        source_type="government_api",
        content_hash="hash",
        text=json.dumps(payload),
        metadata={"content_type": "application/geo+json"},
    )

    claims = EvidenceExtractor().extract_claims(task, [source])

    assert len(claims) == 1
    assert "removed-event is not present" in claims[0].text
    assert "current-event" not in claims[0].text
    assert not _need_is_covered("magnitude", claims[0].text)


def test_commercial_passages_keep_exact_operator_failure_and_independent_context() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Vocal to sheet music", "metadata": {"topic": "Vocal sheet music transcription"}},
        "data_needed": ["vocal sheet music transcription operator experience", "vocal sheet music transcription existing alternatives",
                        "vocal sheet music workflow tried inaccurate rhythm"],
    })
    source = _source(
        "Skip to main content vocal sheet music transcription workflow navigation.\n"
        "Vocal sheet music transcription is available in a demo and everyone can explore it.\n"
        "I tried converting my hummed vocal to sheet music last week.\nI had to redo the rhythm by hand.\n\n"
        "The editor supports exporting the vocal sheet music to MusicXML.\n"
        "Subscribe to our newsletter for vocal sheet music transcription.\n"
        "Lunch in neighboring cities comes with a free dessert."
    )
    claims = EvidenceExtractor().extract_claims(task, [source])
    excerpts = [claim.evidence_text for claim in claims]
    assert "I tried converting my hummed vocal to sheet music last week.\nI had to redo the rhythm by hand." == excerpts[0]
    assert "The editor supports exporting the vocal sheet music to MusicXML." in excerpts
    assert all(excerpt in source.text and "newsletter" not in excerpt and "dessert" not in excerpt for excerpt in excerpts)
    assert len(excerpts) == len(set(excerpts)) <= 4


def test_commercial_passages_do_not_manufacture_document_coverage_from_repeated_needs() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Shop inventory"},
        "data_needed": ["shop inventory existing alternative", "shop inventory manual operator workflow", "shop inventory case study"],
    })
    source = _source("I spent hours correcting our shop inventory in a spreadsheet after every order.")
    claims = EvidenceExtractor().extract_claims(task, [source])
    assert len(claims) == 1 and claims[0].evidence_text == source.text


def test_commercial_excerpt_keeps_action_and_outcome_across_three_sentences_but_not_authors() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Live pitch correction monitor"},
        "data_needed": ["live pitch correction monitor audio routing"],
    })
    account = "I tested live pitch correction in the monitor. The plugin responded to the microphone. It wasn't working in the monitor output."
    source = _source(f"{account}\n\nI tried a different monitor routing configuration.\n\nThis output failed in a separate setup.")
    quotes = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert quotes[0] == account
    assert all("\n\n" not in quote and quote in source.text for quote in quotes)


def test_commercial_extractor_retains_contiguous_comparison_rows_as_one_passage() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Monophonic vocal notation"},
        "data_needed": ["vocal music editable notation MIDI export official features comparison plans"],
    })
    source = _source(
        "Compare product plans\n\nCapability | Free | Pro\n\n"
        "Notation from monophonic vocals | Yes | Yes\n\nEditable notation | Yes | Yes\n\n"
        "Export MIDI* | No | Yes\n\n* Not available on mobile.\n\nRead the installation guide."
    )
    claims = EvidenceExtractor().extract_claims(task, [source])
    assert any("Capability | Free | Pro" in claim.evidence_text and "Export MIDI* | No | Yes" in claim.evidence_text
               and "* Not available on mobile." in claim.evidence_text for claim in claims)
    assert all(claim.evidence_text in source.text for claim in claims)


def test_long_comparison_chart_preserves_requested_export_and_qualifier() -> None:
    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Monophonic vocal notation", "metadata": {"topic": "Monophonic vocal notation"}},
        "data_needed": ["vocal monophonic notation editable MIDI export mobile official comparison plans",
                        "vocal monophonic score notation manual correction"],
    })
    rows = ["| Capability | Basic | Premium |", *[
        f"| {item} | Yes | Yes |" for item in (
            "Monophonic voice notation", "MIDI live recording", "Editable sheet music", "Vocal tuning",
            "Import MIDI", "Automatic key detection", "Track voicing", "Save tracks", "Edit rhythms",
            "Playback", "Automatic harmonies", "Compare plans", "Live microphone input",
        )
    ], "| Export MIDI* | No | Yes |", "* Not available on mobile."]
    source = _source("\n\n".join(rows))
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert any("Export MIDI* | No | Yes" in excerpt and "* Not available on mobile." in excerpt for excerpt in excerpts)
    assert all(excerpt in source.text for excerpt in excerpts)


def test_access_prerequisite_rejects_examples_and_out_of_order_records():
    auction = publisher_artifact_kind('equipment auction payment confirmation pickup release terms "release letter"')
    url = "https://auction.example/legal/buyer-payment-policy"
    assert auction == "auction_pickup_payment"
    assert is_publisher_artifact(auction, url, "Auction buyer payment policy", "")
    condition = "Our auction team confirms the seller's receipt of the Auction Payment."
    effect = "Following such confirmation, the seller will issue a release letter for the auction item."
    assert publisher_artifact_passage(auction, f"{condition} {effect}") == "auction_pickup_payment_rule"
    assert not publisher_artifact_passage(auction, f"{condition}\n[Page 2]\n{effect}")
    assert not publisher_artifact_passage(auction, f"{condition}\n\n{effect}")
    assert not publisher_artifact_passage(auction, "The seller confirms auction payment only after pickup.")
    assert not publisher_artifact_passage(auction, "Storage fees must be paid in full before pickup.")
    assert not is_publisher_artifact(auction, "https://auction.example/encyclopedia/pickup", "Auction buyer payment policy", "")

    kitchen = publisher_artifact_kind('shared commercial kitchen "proof of insurance" "before kitchen use" member requirements')
    assert kitchen == "kitchen_use_intake"
    url = "https://share.example/getting-started"
    clause = "Proof of insurance is required before using the kitchen."
    assert is_publisher_artifact(kitchen, url, "Getting started | Shared Commercial Kitchen", clause)
    assert not is_publisher_artifact(kitchen, url, "Commissary Kitchen Requirements: Standards and Permits", clause)
    assert publisher_artifact_passage(kitchen, clause) == "kitchen_use_intake_rule"
    assert not publisher_artifact_passage(kitchen, "Proof of insurance is optional before using the kitchen.")
    assert not publisher_artifact_passage(kitchen, "Proof of insurance is collected only after kitchen use.")
    assert not publisher_artifact_passage(kitchen, "Our kitchen introduces its insurance policies before kitchen use.")
    assert not is_publisher_artifact(kitchen, "https://licensing.example/business-licensing/requirements", "Kitchen Requirements", clause)
    assert publisher_artifact_passage(kitchen, "Proof of insurance is required prior to renting the kitchen.") == "kitchen_use_intake_rule"


def test_production_timing_table_keeps_the_condition_with_the_published_rate():
    row = "Production time | When does printing start? | Five working days from proof approval."
    assert publisher_artifact_passage("production_proof_approval", row) == "production_proof_release_sequence"
    assert not publisher_artifact_passage("production_proof_approval", row.replace("from", "before"))
    assert not publisher_artifact_passage("production_proof_approval", row.replace("Five working", "Typically five working"))
    assert not publisher_artifact_passage("production_proof_approval", "Production time | When does printing start? | Five working days.\n\nFrom proof approval clients can order other services.")


def test_trade_terms_can_name_an_approved_mockup_or_a_final_repair_cost():
    query = "uniform embroidery artwork mockup approval production begins order policy"
    assert publisher_artifact_kind(query) == "production_proof_approval"
    assert publisher_artifact_passage("production_proof_approval", "Production only starts after you approve the mockup.", query=query)
    assert publisher_artifact_passage("production_proof_approval", "Before production, we provide a detailed work order proof for approval.", query=query)
    assert not publisher_artifact_passage("production_proof_approval", "You can approve the mockup after production starts.", query=query)
    assert publisher_artifact_passage("repair_diagnostic_terms", "Our diagnostic fee will be credited toward the final cost of repairs.") == "repair_diagnostic_credit"
    assert not publisher_artifact_passage("repair_diagnostic_terms", "Our diagnostic fee will not be credited toward the final cost of repairs.")


def test_venue_access_primary_document_prefers_the_issuer_rule_over_planning_advice():
    query = "event venue vendor guidelines load-in approved contracted rental time setup policies"
    doc = "https://rentalvenue.example/vendor-guidelines"
    guide = "https://rentalvenue.example/guides/vendor-setup"
    rule = "Event vendors have access to the event space starting at the contracted rental time unless early access is approved."
    kind = publisher_artifact_kind(query)
    assert kind == "venue_access_terms"
    assert is_publisher_artifact(kind, doc, "Event Venue Vendor Guidelines", rule)
    assert not is_publisher_artifact(kind, guide, "Event Venue Vendor Guidelines", rule)
    assert not is_publisher_artifact(kind, "https://planning.example/vendor-faq", "Questions to ask your event venue", rule)
    assert not is_publisher_artifact(kind, "https://rentalvenue.example/tag/event-venue-agreement", "Venue Agreements", rule)
    assert not publisher_artifact_passage(kind, "The average vendor setup lasts 45 minutes.")
    assert not publisher_artifact_passage(kind, "All vendors must park in designated parking areas.")
    assert publisher_artifact_passage(kind, rule) == "venue_vendor_access_condition"

    task = AcquisitionTask.model_validate({
        "domain": "commercial_discovery", "task_type": "commercial_discovery_research",
        "entity": {"name": "Event photographers", "metadata": {"topic": "Event photographers"}},
        "data_needed": [query], "source_policy": {"primary_document_queries": [query]},
    })
    source = _source(f"Vendor Guidelines\n\n{rule}\n\nPhoto booths are welcome at our venue.").model_copy(
        update={"source_url": doc, "title": "Event Venue Vendor Guidelines"},
    )
    excerpts = [claim.evidence_text for claim in EvidenceExtractor().extract_claims(task, [source])]
    assert rule in excerpts and all(excerpt in source.text for excerpt in excerpts)


def test_issuer_feature_and_damage_artifacts_require_the_document_and_the_operating_action():
    audio = "ACX audiobook audio analysis tool FAQ site:acx.com"
    freight = "freight carrier cargo claims delivery receipt visible damage instructions site:tforcefreight.com"
    audio_kind, freight_kind = map(publisher_artifact_kind, (audio, freight))
    assert audio_kind == "publisher_audio_submission_check"
    assert freight_kind == "carrier_delivery_exception"
    assert is_publisher_artifact(audio_kind, "https://help.acx.com/s/article/acx-audio-analysis-tool-faq-s",
                                 "Audio Analysis Tool FAQs", "Analyze audio files.")
    assert not is_publisher_artifact(audio_kind, "https://acx.com.second.example/help/article/audio-analysis",
                                     "Audio Analysis Tool FAQs", "Analyze audio files.")
    assert not is_publisher_artifact(freight_kind, "https://logistics.example/blog/cargo-claims",
                                     "Freight cargo claims", "Write damage on the delivery receipt.")
    assert is_publisher_artifact(freight_kind, "https://freight.example/ltl/apps/CargoClaimsInformation",
                                 "Freight cargo claims", "Write damage on the delivery receipt.")
    assert publisher_artifact_passage(audio_kind, "The tool checks audio for RMS, peak levels, and spacing.") == "publisher_audio_check_scope"
    assert publisher_artifact_passage(freight_kind, "Write the damage description on both copies of the delivery receipt.") == "carrier_damage_notation"
    assert not publisher_artifact_passage(freight_kind, "The driver may wait while you review the delivery receipt.")
