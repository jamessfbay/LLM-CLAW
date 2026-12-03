from __future__ import annotations

import re
from urllib.parse import unquote, urlparse


_SERVICE_PREP = re.compile(r"\b(?:pre[- ]?(?:scanning|processing|production|delivery)|prepar\w*|"
                           r"manual handling|special handling|setup (?:labor|labour|work)|staple removal|"
                           r"remov\w* (?:of )?staples?)\b", re.I)
_PREP_PRICE = re.compile(r"\b(?:fees?|costs?|charges?|rates?|prices?|pricing|quoted|billed)\b", re.I)
_GARMENT_WORK = re.compile(r"\b(?:bead\w*|embellish\w*|minor repairs?|spot treatment|stain treatment|heavily soiled)\b", re.I)
_PROOF = re.compile(r"\b(?:digital|artwork|current|production) proof\b|\b(?:proof approval|approved proof)\b", re.I)
_PRODUCTION = re.compile(r"\b(?:production|manufactur\w*|weaving|printing|engraving|embroider\w*|stitching)\b", re.I)
_PROOF_DECISION = re.compile(r"\b(?:approv\w*|reject\w*|sign[- ]off|request changes?|make changes?)\b", re.I)
_BEFORE_PRODUCTION = re.compile(
    rf"(?:{_PROOF_DECISION.pattern})[^.!?]{{0,120}}\bbefore\b[^.!?]{{0,44}}(?:{_PRODUCTION.pattern})|"
    rf"(?:{_PRODUCTION.pattern})[^.!?]{{0,85}}\b(?:until|unless|once|after)\b[^.!?]{{0,90}}(?:{_PROOF_DECISION.pattern})", re.I,
)
_PROOF_TIMING_ROW = re.compile(
    r"\b(?:production|printing|turnaround|lead) time\s*\|[^\n]{0,220}\|"
    r"[^.\n]{0,180}\b(?:from|after) (?:customer(?:'s)? )?proof approval\b", re.I,
)
_PROOF_REVIEW_OFFER = re.compile(
    r"\bbefore (?:final )?(?:production|printing|embroidery|stitching)[, ]{1,5}we (?:provide|send|issue) "
    r"[^.!?]{0,85}\bproof\b[^.!?]{0,45}\bfor (?:customer |your )?approval\b", re.I,
)
_MAKEUP = re.compile(r"\bmake[- ]?ups?(?:\s+(?:lessons?|classes?|sessions?|credits?|tokens?))?\b", re.I)
_MAKEUP_RULE = re.compile(r"\b(?:must|only|may not|cannot|ineligible|not eligible|eligible|expire\w*|subject to|"
                          r"required|at least|up to)\b", re.I)
_MAKEUP_CONDITION = re.compile(r"\b(?:advance|before|after|hours?|days?|weeks?|absences?|cancel\w*|enroll\w*|"
                               r"capac\w*|availab\w*|level|expired?|no[- ]shows?)\b", re.I)
_INSTALL_HOLD = re.compile(
    r"\b(?:(?:do not|shall not|must not)\s+(?:proceed|start|commence|begin|install\w*)[^.!?]{0,95}\b(?:until|unless|without)\b|"
    r"(?:proceed|start|commence|begin)\b[^.!?]{0,86}\bonly after\b)", re.I,
)
_INSTALL_CONDITION = re.compile(
    r"\b(?:substrates?|sub[- ]?(?:bases?|grades?|surfaces?)|site (?:work|preparation|conditions?)|"
    r"base (?:course|preparation)|surface (?:preparation|conditions?)|foundation|existing (?:floor|surfaces?)|"
    r"(?:site|floor|moisture) test\w*|equipment (?:placement|installation))\b", re.I,
)
_INSTALL_SUBJECT_SKIP = {"commercial", "residential", "independent", "industrial", "contractor", "service", "installation"}
_PAID = re.compile(r"\b(?:payments? (?:confirmation|status|clearance|received|has been received|was received|in full)|"
                   r"(?:auction|full|cleared) payment|receipt of (?:the )?(?:auction )?payment|paid in full|confirmed payment)\b", re.I)
_PICKUP_OR_RELEASE = re.compile(r"\b(?:release (?:letter|authoriz\w*|the auction item|the lot)|"
                               r"(?:items?|lots?|equipment) (?:will not be|shall be|are) released|pick[- ]?up|collect\w* the item|remov\w* the lot)\b", re.I)
_ACCESS_RECORD = re.compile(r"\b(?:insurance|permits?|food safety certificate\w*|orientation|signed (?:lease|agreement))\b", re.I)
_KITCHEN_USE = re.compile(r"\b(?:kitchen (?:use|access|time)|(?:using|renting|booking) the (?:kitchen|facility)|use (?:of |the )?(?:the )?(?:kitchen|facility)|access (?:to )?(?:the )?(?:kitchen|facility))\b", re.I)
_BEFORE_ACCESS = re.compile(r"\b(?:before|prior to|only after|following (?:such|the|receipt|confirm\w*)|(?:must|shall)[^.!?]{0,120}until|"
                            r"not [^.!?]{0,55}until|prerequisites? before|if[^.!?]{0,105}(?:will be issued|will be granted))\b", re.I)


def publisher_artifact_kind(query: str) -> str:
    """Identify requests for a publisher's commercial artifact, not advice about one."""
    if all(re.search(pattern, query, re.I) for pattern in (
        r"\b(?:laundr\w*|linen\w*)\b", r"\bdelivery\b", r"\bcounts?\b",
        r"\b(?:shortages?|discrepanc\w*)\b", r"\b(?:terms|agreement|policy)\b",
    )):
        return "delivery_count_remedy"
    if (re.search(r"\bgroup (?:tickets?|bookings?|sales)\b", query, re.I)
            and re.search(r"\bseats?\b", query, re.I) and re.search(r"\breleas\w*\b", query, re.I)
            and re.search(r"\b(?:deposit|payment|final count)\b", query, re.I)):
        return "group_seat_release_terms"
    if (re.search(r"\bice (?:machines?|makers?)\b", query, re.I)
            and re.search(r"\b(?:owner|instruction|maintenance|service) manuals?\b", query, re.I)
            and re.search(r"\b(?:descal\w*|scale remover)\b", query, re.I)):
        return "equipment_service_materials"
    if (re.search(r"\bsheet[- ]metal\b", query, re.I)
            and re.search(r"\bdrawing (?:bom )?revision\b", query, re.I)
            and re.search(r"\b(?:rfqs?|quotation)\b", query, re.I)
            and re.search(r"\b(?:material certificat\w*|drawing bom revision numbers)\b", query, re.I)):
        return "fabrication_quote_intake"
    if re.search(r"\bcompleted project operator case study\b", query, re.I):
        return "operator_project_case"
    if re.search(r"\bmunicipal permit office\b", query, re.I):
        return "municipal_permit_requirements"
    if re.search(r"\bmeasured readings\b", query, re.I) and re.search(r"\bout of range flags\b", query, re.I):
        return "measured_range_flags"
    if re.search(r"\brental return inspection\b", query, re.I) and re.search(r"\bdeposit deductions\b", query, re.I):
        return "rental_deposit_disposition"
    if re.search(r"\bwedding (?:dress|gown) preservation\b", query, re.I) and re.search(r"\bbead\w*\b", query, re.I):
        return "garment_preservation_pricing"
    if ((_PROOF.search(query) or re.search(r"\bmockup approval\b", query, re.I))
            and re.search(r"\b(?:order process|order policy)\b", query, re.I) and _PRODUCTION.search(query)):
        return "production_proof_approval"
    if _MAKEUP.search(query) and re.search(r"\beligibility\b", query, re.I) and re.search(r"\b(?:policy|faq)\b", query, re.I):
        return "class_makeup_eligibility"
    if re.search(r"\binstallation site conditions specifications\b", query, re.I):
        return "installation_site_release"
    if re.search(r"\bpayment confirmation pickup release terms\b", query, re.I):
        return "auction_pickup_payment"
    if re.search(r"\bproof of insurance\b", query, re.I) and re.search(r"\bkitchen use\b", query, re.I):
        return "kitchen_use_intake"
    if re.search(r"\bmember access orientation booking policy\b", query, re.I):
        return "facility_access_conditions"
    if (re.search(r"\brental certificate of insurance (?:submission requirement|required booking policy|additional insured terms)\b", query, re.I)
            or re.search(r"\boriginal rental agreement\b.+\bhourly reservations\b.+\bcertificate of insurance\b", query, re.I)):
        return "facility_insurance_intake"
    if (re.search(r"\b(?:assisted session minimum duration booking terms|minimum booking[\"']? engineer included rental rates)\b", query, re.I)
            or re.search(r"\boriginal pricing or booking\b.+\bengineer\b.+\bminimum booking duration\b", query, re.I)):
        return "facility_assisted_session"
    if re.search(r"\brental terms setup teardown within booking\b", query, re.I):
        return "facility_use_window"
    if re.search(r"\bhourly studio rates cancellation policy\b|\bhourly bookings and their cancellation policy\b|"
                 r"\bstudio rates\b.*\bcancellation fees?\b.*\bper (?:booked )?studio hour\b|"
                 r"\brates cancellation fees? studio time cancelled [\"']studio hour[\"']", query, re.I):
        return "facility_hourly_cancellation"
    if re.search(r"\bbooking cancellation policy late cancellations refunds\b", query, re.I):
        return "facility_cancellation_terms"
    if re.search(r"\bbooking rules setup buffer cancellation session turnaround terms\b", query, re.I):
        return "facility_reservation_conditions"
    if (re.search(r"\b(?:preparation charges|document preparation|staple removal)\b", query, re.I)
            and re.search(r"\b(?:price list|rate sheet|original contract|pricing terms)\b", query, re.I)):
        return "service_prep_pricing"
    if (re.search(r"\brepair\b", query, re.I) and re.search(r"\b(?:diagnostic|bench) fee\b", query, re.I)
            and re.search(r"\b(?:deposit|credit)\b", query, re.I) and re.search(r"\bservice policy\b", query, re.I)):
        return "repair_diagnostic_terms"
    if (re.search(r"\bpurchase order\b", query, re.I)
            and re.search(r"\b(?:parts substitution|specification change deviation)\b", query, re.I)
            and re.search(r"\b(?:written buyer approval|customer written authorization)\b", query, re.I)):
        return "buyer_change_approval_terms"
    if (re.search(r"\b(?:export shipment sales terms|sourcing terms shipment)\b", query, re.I)
            and re.search(r"\bquality claims buyer seller\b", query, re.I)):
        return "shipment_claim_terms"
    if (re.search(r"\bsupplier quality requirements\b", query, re.I)
            and re.search(r"\bmaterial test reports?\b", query, re.I)
            and re.search(r"\bspecification revision\b", query, re.I)):
        return "purchase_quality_requirements"
    if re.search(r"\baudiobooks?\b", query, re.I) and re.search(r"\b(?:audio lab|audio analysis tool)\b", query, re.I):
        return "publisher_audio_submission_check"
    if (re.search(r"\bfreight carrier\b", query, re.I) and re.search(r"\bdelivery receipt\b", query, re.I)
            and re.search(r"\b(?:cargo claims|loss damage claims)\b", query, re.I)):
        return "carrier_delivery_exception"
    if re.search(r"\bdeposition transcript\b", query, re.I) and re.search(
        r"\bstandard turnaround\b|\brush transcript delivery\b", query, re.I,
    ) and re.search(r"\b(?:rush rates?|surcharge|page rate|per page)\b", query, re.I):
        return "transcript_delivery_pricing"
    if re.search(r"\b(?:rate sheet|cost calculator)\b", query, re.I) and re.search(
        r"\b(?:appearance fee|per page|turnaround|expedited|reporter time)\b", query, re.I,
    ):
        return "service_pricing"
    if re.search(r"\b(?:rfq|rfp|ifb)\b", query, re.I) and re.search(r"\bofficial bid document\b", query, re.I):
        return "issuer_bid"
    if re.search(r"\bofficial accessibility standard\b", query, re.I):
        return "accessibility_standard"
    if re.search(r"\binclement weather closure\b", query, re.I) and re.search(r"\brefund policy\b", query, re.I):
        return "event_weather"
    if (re.search(r"\bevent venue\b", query, re.I) and re.search(r"\bvendor load[- ]in\b|\bvendor guidelines\b", query, re.I)
            and re.search(r"\b(?:policy|policies|procedures|rental agreement)\b", query, re.I)):
        return "venue_access_terms"
    if re.search(r"\bcalibration\b", query, re.I):
        if re.search(r"\bas found\b", query, re.I) and re.search(r"\bquality manual\b", query, re.I):
            return "calibration_certificate"
        if re.search(r"\bscope of accreditation\b", query, re.I) and re.search(r"\bmeasurement capability\b", query, re.I):
            return "calibration_scope"
    if re.search(r"\b(?:takeoff|quantity survey)\b", query, re.I) and re.search(
        r"\b(?:blueprint|pdf|site plan)\b", query, re.I,
    ):
        return "plan_takeoff"
    return ""


def is_artifact_editorial(url: str) -> bool:
    path = unquote(urlparse(url).path).casefold()
    return bool(re.search(r"/(?:blogs?|guides?|insights|comparisons?|directories|forums?|news|templates?)(?:[-_/]|$)", path))


def is_publisher_artifact(kind: str, url: str, title: str, snippet: str) -> bool:
    path = urlparse(url).path.casefold()
    if kind == "operator_project_case":
        return bool(re.search(r"/(?:case[-_]?stud(?:y|ies)|project[-_]?profiles|completed[-_]?projects)/[^/]+", path)
                    and not is_artifact_editorial(url)
                    and not re.search(r"\b(?:template|sample|hypothetical|roundup|how to write)\b", title, re.I))
    if kind == "municipal_permit_requirements":
        host = (urlparse(url).hostname or "").casefold()
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\.(?:gov|gov\.[a-z]{2}|gc\.ca)\Z", host)
                    and re.search(r"\b(?:permits?|ordinance|zoning|building code)\b", surface, re.I)
                    and re.search(r"\b(?:application|requirements?|checklist|instructions?|must|required|submit|eligible|standards?|limits?)\b",
                                  f"{surface} {snippet}", re.I)
                    and not re.search(r"\b(?:blogs?|news|opinion|forums?|directories)\b", unquote(path), re.I)
                    and not re.search(r"\b(?:sample|template|news release|job opening)\b", surface, re.I))
    if kind == "accessibility_standard":
        host = (urlparse(url).hostname or "").casefold()
        return bool(host.endswith(".gov") and (re.search(r"/(?:topics|resources|guides|chapter)/[^/]+", path)
                                                or re.search(r"/design-standards/[^/]*parking", path))
                    and re.search(r"\b(?:accessibility|accessible)\b", f"{title} {snippet}", re.I)
                    and re.search(r"\b(?:parking|parking spaces)\b", f"{title} {snippet}", re.I))
    if is_artifact_editorial(url):
        return False
    combined = f"{title} {snippet}"
    if kind == "delivery_count_remedy":
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:terms|agreement|client guidelines|t\s*&\s*cs)\b", surface, re.I)
                    and re.search(r"\b(?:laundr\w*|linen\w*|uniforms?|shortages?|discrepanc\w*)\b",
                                  f"{surface} {snippet} {urlparse(url).hostname or ''}", re.I)
                    and not re.search(r"\b(?:software|template|comparison)\b", surface, re.I))
    if kind == "group_seat_release_terms":
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:group (?:sales|tickets?|bookings?|reservations?)|terms and conditions|faq)\b",
                              surface, re.I)
                    and re.search(r"\b(?:box office|theat(?:er|re)|performance|group tickets?|group sales)\b",
                                  f"{surface} {snippet}", re.I)
                    and not re.search(r"\b(?:software|reviews?|compare|comparison|templates?|guide)\b", surface, re.I))
    if kind == "equipment_service_materials":
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:instructions?|manuals?|handbook|technicians?|service bulletin|models?|series)\b", surface, re.I)
                    and re.search(r"\b(?:ice (?:machines?|makers?)|ice making equipment|cuber\w*)\b", f"{surface} {snippet}", re.I)
                    and not re.search(r"\b(?:reviews?|comparison|retailer|manuals library|home ice machines?)\b", surface, re.I))
    if kind == "fabrication_quote_intake":
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:sheet metal|fabricat\w*|metal enclosures?)\b", f"{surface} {snippet}", re.I)
                    and re.search(r"\b(?:fabricat\w*|enclosures?|quot\w*|rfq|contact|services?)\b", surface, re.I)
                    and not re.search(r"/(?:posts?|resources)(?:[-_/]|$)", path)
                    and not re.search(r"\b(?:software|how to quote|cost guide|templates?|example|comparison)\b", surface, re.I))
    if kind in {"facility_access_conditions", "facility_reservation_conditions", "facility_use_window", "facility_cancellation_terms"}:
        label = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(
            re.search(r"\b(?:policy|policies|terms|faq|faqs|handbook|rules|requirements?|membership|open studio schedule)\b", label, re.I)
            and re.search(r"\b(?:rehearsal|studios?|rooms?|shops?|makerspaces?|equipment|facility)\b", f"{label} {snippet}", re.I)
            and not re.search(r"\b(?:template|what to look for|examples?|software|industry guide|compare|comparison)\b", label, re.I)
            and not re.search(r"/(?:blogs?|posts?|news|reviews?|directories|privacy|why|how-to)(?:[-_/]|$)", path)
        )
    if kind in {"facility_insurance_intake", "facility_assisted_session", "facility_hourly_cancellation"}:
        surface = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:policy|policies|terms|faqs?|pricing|rates?|book(?:ing)?|rentals?)\b", surface, re.I)
                    and re.search(r"\b(?:studios?|venue|rehearsal|rooms?|facility|podcast)\b", f"{surface} {snippet}", re.I)
                    and not re.search(r"\b(?:template|best practices|examples?|guide|compare|comparison)\b", surface, re.I)
                    and not re.search(r"/(?:blogs?|posts?|news|directories|how-to|why|privacy)(?:[-_/]|$)", path))
    if kind in {"auction_pickup_payment", "kitchen_use_intake"}:
        label = re.sub(r"[-_/]+", " ", unquote(path))
        page = f"{url} {label} {combined}"
        if (re.search(r"/(?:encyclopedia|toolkits?|directories|resources|articles|how-to|comparison|reference)(?:[-_/]|$)|/20\d\d/\d{1,2}/", path)
                or re.search(r"\b(?:template|sample agreement|guide|best practices|legal overview|buyer['’]s guide)\b", title, re.I)):
            return False
        if kind == "auction_pickup_payment":
            return bool(re.search(r"\bauction\w*\b", page, re.I) and re.search(
                r"\b(?:polic(?:y|ies)|terms|agreement|auction conditions|sale conditions)\b", f"{label} {title}", re.I,
            ))
        return bool(not re.search(r"/(?:business-licensing|regulatory-guides)(?:/|$)", path)
                    and not re.search(r"\b(?:standards and permits|what to know|what you need to know|new kitchen user onboarding checklist)\b",
                                  f"{label} {title}", re.I)
                    and re.search(r"\bkitchen\w*\b", page, re.I) and (
            re.search(r"\b(?:requirements?|agreement|membership|getting started|onboarding|application|rental|polic(?:y|ies)|faq)\b", f"{label} {title}", re.I)
            or (urlparse(url).hostname or "").endswith(".gov")
            and re.search(r"\b(?:commercial|entrepreneurs?) kitchen\b", title, re.I)
        ))
    if kind == "installation_site_release":
        host = (urlparse(url).hostname or "").casefold()
        page = f"{unquote(path).replace('-', ' ')} {title}"
        issuer = re.search(r"\.(?:gov|edu|gov\.[a-z]{2}|gc\.ca)\Z", host)
        procurement_path = re.search(r"\b(?:specifications?|bid\w*|documentcenter|tender\w*|project manual)\b", page, re.I)
        manufacturer_path = re.search(r"/(?:specifications?|technical[-_]specifications?|installation[-_]instructions?|product[-_]specifications?|systems?)(?:[-_/]|$)", path)
        if re.search(r"\b(?:example|template|sample|summary|how to|aggregator)\b", page, re.I):
            return False
        return bool((issuer and (path.endswith(".pdf") or procurement_path)) or
                    (manufacturer_path and re.search(r"\b(?:install\w*|site conditions|substrate)\b", combined, re.I)))
    if kind == "production_proof_approval":
        return bool(not re.search(r"/20\d\d/\d{1,2}/|/(?:resources|comparison|reviews|how-to)[:/_-]", path)
                    and not re.search(r"\b(?:guides?|software comparison|templates?|mockup generator)\b", title, re.I)
                    and (_PROOF.search(combined) or re.search(r"\b(?:terms|policy|order process|faq)\b", f"{path} {title}", re.I)))
    if kind == "class_makeup_eligibility":
        surface = unquote(path).replace("-", " ")
        return bool(not re.search(r"/20\d\d/\d{1,2}/|/(?:education|resources|articles|how-to)(?:[-_/]|$)", path)
                    and re.search(r"\b(?:policies|policy|faq|faqs|frequently asked questions|handbook|terms|make\s?ups?)\b", f"{surface} {title}", re.I)
                    and not re.search(r"\b(?:guide|templates?|policy examples|best software|comparison)\b", title, re.I)
                    and (_MAKEUP.search(combined) or re.search(r"\b(?:school|academy|classes|lessons)\b", title, re.I)))
    if kind == "garment_preservation_pricing":
        surface = unquote(path).replace("-", " ")
        return bool(not re.search(r"/20\d\d/\d{1,2}/", path)
                    and re.search(r"\b(?:faq|frequently asked questions|order form|wedding gowns?|"
                                  r"wedding (?:dress|gown) (?:cleaning|preservation))\b", f"{surface} {title}", re.I)
                    and re.search(r"\b(?:wedding|bridal)\b", f"{url} {combined}", re.I)
                    and re.search(r"\bpreserv\w*\b", f"{url} {combined}", re.I)
                    and not re.search(r"\b(?:price guide|cost guide|how much (?:does|should)|price comparison|alterations price)\b", title, re.I))
    if kind == "service_prep_pricing":
        surface = re.sub(r"[-_/+]+", " ", unquote(path))
        return bool(re.search(r"\b(?:pricing|pricelist|prices?|price list|rates?|rate card|contract|agreement|terms)\b",
                              f"{surface} {title}", re.I)
                    and not re.search(r"/(?:resources|articles|bpo|lists?|roundups?)(?:/|$)", path, re.I)
                    and not re.search(r"\b(?:template|sample|guide|how to|pricing comparison|market average)\b", f"{surface} {title}", re.I)
                    and (_SERVICE_PREP.search(combined) or re.search(r"\b(?:scope|project volume|service proposal)\b", combined, re.I)))
    if kind == "measured_range_flags":
        return bool(re.search(r"\b(?:testing|measure\w*|parameters?|readings?|sensor\w*)\b", combined, re.I)
                    and not re.search(r"\b(?:reviews?|best software|templates?)\b", title, re.I))
    if kind == "rental_deposit_disposition":
        surface = unquote(path).replace("-", " ")
        return bool(re.search(r"\b(?:policies|policy|terms|agreement|contract|faq)\b", surface)
                    and re.search(r"\b(?:rent\w*|deposit\w*)\b", combined, re.I))
    if kind == "repair_diagnostic_terms":
        surface = re.sub(r"[-_/]+", " ", unquote(path))
        return bool(re.search(r"\b(?:policies|policy|repair|repairs|service terms|services|faq)\b", f"{surface} {title}", re.I)
                    and not re.search(r"\b(?:software|comparison|examples?|sample|templates?|documentation)\b", surface)
                    and re.search(r"\b(?:repair\w*|diagnos\w*|bench fee)\b", combined, re.I))
    if kind == "buyer_change_approval_terms":
        label = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:purchase order|terms of purchase|supplier quality)\b", label, re.I)
                    and not re.search(r"\b(?:sample|template|draft|military|weapons?|government contracts?)\b", label, re.I)
                    and not re.search(r"/(?:articles|resources|examples?|samples?)\b", path, re.I))
    if kind == "shipment_claim_terms":
        label = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(re.search(r"\b(?:terms|conditions of sale|sales contract|supplier agreement)\b", label, re.I)
                    and not re.search(r"\b(?:draft|template|example|sample contract)\b", label, re.I)
                    and re.search(r"\b(?:shipments?|cargo|export|sourcing|incoterms?)\b", f"{label} {snippet}", re.I))
    if kind == "purchase_quality_requirements":
        label = re.sub(r"[-_/]+", " ", f"{unquote(path)} {title}")
        return bool(not re.search(r"/(?:articles|resources|examples?|samples?)(?:[-_/]|$)", path)
                    and re.search(r"\b(?:supplier quality|purchase order (?:quality|clauses|specifications)|quality clauses|po standard clauses)\b|supplierquality", label, re.I)
                    and not re.search(r"\b(?:sample|example|template)\b", label, re.I))
    if kind == "publisher_audio_submission_check":
        host = (urlparse(url).hostname or "").casefold()
        return bool((host == "acx.com" or host.endswith(".acx.com"))
                    and re.search(r"/(?:audiolab|audio-lab)(?:/|$)|/(?:help|s)/article/", path)
                    and re.search(r"\baudio\b", combined, re.I)
                    and re.search(r"\b(?:analysis|lab|submissions?|checks?)\b", combined, re.I))
    if kind == "carrier_delivery_exception":
        return bool(re.search(r"cargoclaim|cargo[-_/]?claim|(?:loss|damage)[-_]?guide|rules[-_]?tariff", path)
                    and re.search(r"\b(?:freight|carrier|cargo)\b", combined, re.I)
                    and re.search(r"\b(?:claims?|damage|delivery receipt)\b", combined, re.I))
    if kind == "event_weather":
        return bool((path.endswith(".pdf") or re.search(r"terms|polic(?:y|ies)|vendor[-_/](?:handbook|rules|application|guidelines)", path))
                    and re.search(r"\b(?:markets?|events?|organizers?)\b", combined, re.I)
                    and re.search(r"\b(?:weather|rain|refunds?|credits?)\b", combined, re.I))
    if kind == "venue_access_terms":
        path = unquote(path)
        page_label = re.sub(r"[-_/]+", " ", f"{path} {title}")
        return bool(
            not re.search(r"/(?:tags?|categories|archives?)(?:/|$)", path)
            and re.search(r"\b(?:policy|policies|guidelines|faq|faqs|procedures|terms|rules|regulations|agreement|documentcenter)\b", page_label, re.I)
            and re.search(r"\b(?:vendor|venue|rental|event space|exhibitor)\w*\b", combined, re.I)
            and not re.search(r"\b(?:templates?|what to ask|questions to ask|how to choose|sample timeline)\b", title, re.I)
        )
    if kind == "calibration_certificate":
        return bool(re.search(r"quality[-_/ ]?manual|/qm/|nonconform\w*[-_/](?:polic|procedure)|quality[-_/]procedure", path)
                    and re.search(r"\b(?:calibration|calibrated)\b", combined, re.I)
                    and re.search(r"\b(?:certificate|tolerance|quality(?: system)? manual|as found)\b", combined, re.I))
    if kind == "calibration_scope":
        return bool((path.endswith(".pdf") or re.search(r"accredit\w*|scope[-_/]", path))
                    and re.search(r"\bscope of accreditation\b", combined, re.I) and re.search(r"\bcalibration\b", combined, re.I))
    if kind == "transcript_delivery_pricing":
        label = re.sub(r"[-_/]+", " ", f"{path} {title}")
        host = urlparse(url).hostname or ""
        return bool(not host.endswith((".gov", ".gov.uk", ".edu"))
                    and re.search(r"\b(?:faqs?|rates?|pricing|terms|turnaround|transcript orders?)\b", label, re.I)
                    and re.search(r"\b(?:depositions?|court report\w*|reporting)\b", combined, re.I)
                    and not re.search(r"\b(?:proofreading|scoping only|software|template|comparison|"
                                      r"pricing guide|price guide|tools that speed up|how to)\b", label, re.I))
    if kind == "service_pricing":
        return bool(re.search(r"(?:^|[/_-])(?:rates?|pricing|fees|rate[-_]sheet|cost[-_]calculator)(?:[./_-]|$)", path)
                    and re.search(r"\b(?:transcript|deposition|reporter)\w*\b", combined, re.I)
                    and re.search(r"\b(?:per page|appearance fee|expedit\w*|turnaround|calculator)\b|/\s*page\b", combined, re.I))
    if kind == "plan_takeoff":
        return bool((not path.strip("/") or re.search(
            r"^/(?:products?|features?|terms|docs|help|takeoff|blueprints?|pricing)(?:[./_-]|$)", path,
        )) and re.search(r"\b(?:blueprints?|pdfs?|site plans?)\b", combined, re.I)
                    and re.search(r"\b(?:measure\w*|count\w*|detect\w*|takeoff)\b", combined, re.I))
    if kind == "issuer_bid":
        host = (urlparse(url).hostname or "").casefold()
        return bool(re.search(r"\.(?:gov|gov\.[a-z]{2}|edu|gc\.ca)\Z", host)
                    and (path.endswith(".pdf") or re.search(r"/(?:bid|bidproposals|procurement|solicitation|documentcenter)", path))
                    and re.search(r"\b(?:bid\w*|quote|contractor|scope of work|rfq|ifb)\b", combined, re.I))
    return False


def municipal_permit_subject(query: str) -> str:
    prefix = re.split(r"\bpermits?\b", query.casefold(), maxsplit=1)[0]
    words = re.findall(r"[^\W\d_]{3,}", re.sub(r"\b(?:site|filetype):\S+", "", prefix))
    return next((word for word in reversed(words) if word not in {
        "municipal", "local", "city", "county", "building", "construction", "residential", "commercial",
        "when", "required", "official", "application", "requirements", "checklist", "for",
    }), "")


def installation_release_passage(text: str, *, query: str) -> str:
    """Extract a local named-trade condition plus its actual hold instruction."""
    prefix = query.casefold().split("installation site conditions specifications", 1)[0]
    subject = {word for word in re.findall(r"[^\W\d_]{3,}", prefix) if word not in _INSTALL_SUBJECT_SKIP}
    if len(subject) > 1:
        # PDF sections often shorten 'terrazzo flooring' to 'terrazzo' in
        # the examination paragraph. Retain the actual named material.
        subject.discard("flooring")
    if not subject or len(subject) > 6:
        return ""
    choices = []
    for page in re.split(r"(?m)^\[Page \d+\]\s*", text[:1_200_000]):
        if not _INSTALL_HOLD.search(page):
            continue
        for paragraph in re.split(r"\n\s*\n|\n\s*(?=SECTION\s+\d|PART\s+\d\b)", page):
            if not _INSTALL_HOLD.search(paragraph):
                continue
            compact = " ".join(paragraph.split())
            sentences = re.split(r"(?<=[.!?])\s+", compact)
            for i, instruction in enumerate(sentences):
                if not _INSTALL_HOLD.search(instruction) or not re.search(r"\b(?:install\w*|work|placement|application|surfacing)\b", instruction, re.I):
                    continue
                for passage in (instruction, f"{sentences[i - 1]} {instruction}" if i else ""):
                    if not 35 <= len(passage) <= 620 or not _INSTALL_CONDITION.search(passage):
                        continue
                    words = set(re.findall(r"[^\W\d_]{3,}", passage.casefold()))
                    if not subject <= words or re.search(r"\b(?:example only|suggested specification|not binding|hypothetical)\b", passage, re.I):
                        continue
                    choices.append(passage)
                    break
    return min(choices, key=len, default="")


_TABLE_MINIMUM = re.compile(
    r"(?:\d+(?:\.\d+)?|one|two|three|four)\s*[- ]?\s*(?:hours?|hrs?|minutes?)"
    r"\s+(?:booking\s+|session\s+|rental\s+)?minimum\.?|no (?:booking\s+|session\s+|rental\s+)?minimum\.?",
    re.I,
)
_STAFFED_RATE_NAME = re.compile(r"\b(?:with (?:an? )?(?:(?:studio|audio|sound|recording|in-house) )?(?:engineer|technician)|"
                               r"(?:engineer|technician) included|staffed|engineer[- ]assisted)\b", re.I)
_RATE_ROW_EXCLUSION = re.compile(r"\b(?:optional|add[- ]on|extra|overtime|overage|self[- ](?:run|service)|unassisted|unstaffed|minimum|"
                                 r"(?:no|without) (?:an? )?(?:engineer|technician|staff)|not included|"
                                 r"(?:engineer|technician|staff) (?:available|on request))\b", re.I)


_CANCEL_ACTION = re.compile(r"\b(?:cancel\w*|reschedul\w*|no[- ]shows?)\b", re.I)
_NOTICE_HOURS = re.compile(r"\b\d+\s*[- ]?\s*(?:(?:business|working) )?(?:hours?|hrs?|days?)\b", re.I)
_CANCEL_COST = re.compile(r"\b(?:charges?|fees?|refund\w*|credit\w*|payable|billed|deposit)\b", re.I)
_HOURLY_MONEY = re.compile(
    r"(?:[$£€]|(?:USD|CAD|AUD|GBP|EUR)\s+)\s*[\d,.]+\s*(?:flat rate\s+)?(?:/\s*(?:hr|hour)|(?:per|an) hour)\b"
    r"|\bstudio (?:time )?\(per hour\)\s*\|\s*[$£€]\s*[\d,.]+"
    r"|\bhourly studio charges are in effect during\b", re.I,
)
_NARROW_RATE_SCOPE = re.compile(r"\b(?:packages?|memberships?|subscriptions?|overtime|overage|weddings?|events?|"
                                r"licen[sc](?:e|ing)|gift certificates?|digital patch)\b", re.I)

_TRANSCRIPT_STANDARD = re.compile(r"\b(?:standard|ordinary|regular)\b.{0,110}\b(?:deposition transcripts?|transcript turnaround)\b", re.I)
_TRANSCRIPT_DAYS = re.compile(r"\b\d+\s*[- ]?\s*(?:(?:business|calendar|working)\s+)?(?:days?|hours?)\b", re.I)
_TRANSCRIPT_RUSH_BASE = re.compile(r"\b(?:rush|expedit\w*)\b.*\b(?:added to|above|on top of)\b.*\b(?:page rate|per page)\b", re.I)
_TRANSCRIPT_TIER = re.compile(
    r"\b(?:same[- ]day|next[- ]day|\d+(?:st|nd|rd|th)?\s*[- ]?\s*(?:(?:business|calendar|working) )?(?:days?|hours?))\b"
    r".{0,40}(?:\d+(?:\.\d+)?\s*%|[$£€]\s*[\d,.]+\s*(?:/\s*page|per page))", re.I,
)
_TRANSCRIPT_OTHER_PRICE = re.compile(r"\b(?:proofreading|scoping|videograph\w*|printing|late fees|interest rate|shipping)\b", re.I)


def transcript_delivery_price_passages(text: str) -> tuple[list[str], list[str]]:
    """Keep a standard delivery clause and a rush fee physically bound to a tier."""
    lines = text[:120_000].splitlines(keepends=True)
    nonempty = [(i, " ".join(line.strip().strip("*•").split())) for i, line in enumerate(lines) if line.strip()]
    standard, rush = [], []
    for position, (index, line) in enumerate(nonempty):
        if (_TRANSCRIPT_STANDARD.search(line) and _TRANSCRIPT_DAYS.search(line)
                and len(line) <= 560 and not _TRANSCRIPT_OTHER_PRICE.search(line)):
            standard.append("".join(lines[index:index + 1]).strip())
        if _TRANSCRIPT_OTHER_PRICE.search(line):
            continue
        if re.search(r"\b(?:rush|expedit\w*)\b", line, re.I) and _TRANSCRIPT_TIER.search(line) and len(line) <= 600:
            rush.append("".join(lines[index:index + 1]).strip())
        if not _TRANSCRIPT_RUSH_BASE.search(line):
            continue
        for end, row in nonempty[position + 1:position + 4]:
            if row.startswith("#") or "?" in row or _TRANSCRIPT_OTHER_PRICE.search(row) or not _TRANSCRIPT_TIER.search(row):
                break
            proof = "".join(lines[index:end + 1]).strip()
            if len(proof) <= 600:
                rush.append(proof)
    return list(dict.fromkeys(standard)), list(dict.fromkeys(rush))


def hourly_cancellation_passages(text: str) -> tuple[list[str], list[str]]:
    """Retain the operator's timed cancellation clause and actual selling unit separately."""
    rules, prices = [], []
    headings: list[tuple[int, str]] = []
    for block in re.split(r"\n\s*\n", text[:120_000]):
        lines = block.strip().splitlines()
        if not lines:
            continue
        for line in lines:
            line = line.strip()
            if title := re.fullmatch(r"(#{1,6})\s+(.+)", line):
                level = len(title[1])
                headings = [(depth, label) for depth, label in headings if depth < level]
                headings.append((level, title[2]))
                continue
            if (re.fullmatch(r"[A-Z][A-Z &()\d-]{4,80}", line)
                    or re.fullmatch(r"\*\*[^.!?]{4,75}\*\*", line)):
                headings = [(depth, label) for depth, label in headings if depth < 7]
                headings.append((7, line))
                continue
            value = " ".join(line.split()).strip(" *•")
            heading = " ".join(label for _, label in headings)
            if not 20 <= len(value) <= 650 or _NARROW_RATE_SCOPE.search(value) or _NARROW_RATE_SCOPE.search(heading):
                continue
            if (_HOURLY_MONEY.search(value) and not _CANCEL_ACTION.search(value)
                    and re.search(r"\b(?:studio|room|session|recording|rental|booking|hourly rate)s?\b",
                                  f"{value} {heading}", re.I)):
                prices.append(value)
            if not (_CANCEL_ACTION.search(value) and _NOTICE_HOURS.search(value) and _CANCEL_COST.search(value)
                    and not re.search(r"\b(?:for example|typically|generally|software|template|best practice)\b", value, re.I)):
                continue
            # Keep the full paragraph/line when it also carries a waiver or a
            # second tier; a following section's separate terms are excluded.
            rules.append(value)
    return list(dict.fromkeys(rules)), list(dict.fromkeys(prices))


def assisted_rate_table_passages(text: str) -> list[tuple[str, str]]:
    """Return intact blocks (and their staffed row names), not joined page fragments."""
    lines = text[:120_000].splitlines(keepends=True)
    content = [(i, line.strip().strip("*").strip()) for i, line in enumerate(lines) if line.strip()]
    passages = []
    for position, (start, line) in enumerate(content):
        if not _TABLE_MINIMUM.fullmatch(line):
            continue
        for header_index in range(position + 1, min(position + 4, len(content))):
            _, header = content[header_index]
            if "|" not in header:
                if (header.startswith("#") or not header.endswith(".") or len(header) > 150
                        or not re.search(r"\b(?:equipment|amenities|engineer|technician)\b", header, re.I)
                        or re.search(r"\b(?:minimum|except|only|separate|additional|deposit)\b", header, re.I)):
                    break
                continue
            cells = [cell.strip().casefold() for cell in header.strip("|").split("|")]
            hourly = next((i for i, cell in enumerate(cells[1:], 1) if cell in {"hourly", "hourly rate", "per hour"}), None)
            if hourly is None:
                break
            for end, row in content[header_index + 1:header_index + 9]:
                row_cells = [cell.strip() for cell in row.strip("|").split("|")]
                if len(row_cells) != len(cells):
                    break
                name = row_cells[0]
                if (not _STAFFED_RATE_NAME.search(name) or _RATE_ROW_EXCLUSION.search(row)
                        or not re.search(r"\b(?:studio|session|recording|room|rental)s?\b", name, re.I)
                        or not re.fullmatch(r"(?:[$£€]|(?:USD|CAD|AUD|GBP|EUR)\s*)\s*[\d,.]+"
                                            r"(?:\s*(?:/|per\s+)(?:hr|hour))?", row_cells[hourly], re.I)):
                    continue
                quote = "".join(lines[start:end + 1]).strip()
                if len(quote) <= 620:
                    passages.append((quote, name))
            break
    return passages


def equipment_service_material_passage(text: str) -> str:
    """Keep the named material and its limitation together in the same raw sentence."""
    for match in re.finditer(
        r"\buse\s+only\s+(?=[^.!?\f•]{0,240}\b(?:descal\w*|scale\s+remover|cleaner)\b)"
        r"(?=[^.!?\f•]{0,300}\b(?:part\s+(?:number|no\b)|part\s*#|p\s*/\s*n)\s*[:#]?\s*[\d-]{5,}\b)"
        r"[^.!?\f•]{25,310}(?:\.|(?=\s*•)|$)", text, re.I,
    ):
        if not re.search(r"\n\s*\n|\[Page\s+\d+\]|\b(?:for example|optional|equivalent)\b", match[0], re.I):
            return match[0].strip()
    return ""


def equipment_service_document_scope(text: str) -> str:
    """Preserve the original cover separately from the cleaning instruction."""
    cover = re.split(r"\[Page\s+2\]", text[:2200], maxsplit=1, flags=re.I)[0]
    cover = re.sub(r"^\s*\[Page\s+1\]\s*", "", cover, flags=re.I)
    lines = cover.splitlines(keepends=True)
    for i in range(min(16, len(lines))):
        for end in range(i + 1, min(i + 7, len(lines) + 1)):
            scope = "".join(lines[i:end]).strip()
            if (len(scope) <= 410
                    and re.search(r"\b(?:ice (?:machines?|makers?)|cuber\w*)\b", scope, re.I)
                    and re.search(r"\b(?:service manual|maintenance manual|instruction manual|operation manual|manuals?)\b", scope, re.I)
                    and re.search(r"\b(?:[A-Z]{1,8}-?\d{2,6}[A-Z\d-]*|[A-Z]{1,8}\s+(?:[Mm]odel|[Ss]eries)|(?:[A-Z]{2,4},\s*){2}[A-Z]{2,4})\b", scope)):
                return scope
    return ""


def translated_text_review_passage(text: str) -> str:
    """Keep the exact copy control and its external review purpose in one passage."""
    for item in re.finditer(
        r"(?:\beach\s+translated\s+text\s+block\b[^.!?]{0,45}\bcopy\s+(?:icon|button)\."
        r"|\bcopy\s+(?:the\s+)?translated\s+text(?:\s+for\s+proofreading)?\.)"
        r"\s+(?:use\s+it\s+when\s+you\s+need\s+to\s+)?"
        r"(?:share|send|paste)\b[^.!?]{0,190}\b(?:curator|reviewer|proofreader|language\s+specialist)\b[^.!?]{0,90}\.",
        text, re.I,
    ):
        if len(item[0]) <= 350 and not re.search(r"\n\s*#+|\[Page\s+\d+\]|\b(?:could|planned|for example)\b", item[0], re.I):
            return item[0].strip()
    return ""


def publisher_artifact_passage(kind: str, text: str, *, query: str = "") -> str:
    if kind == "delivery_count_remedy":
        for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            clause = " ".join(sentence.split())
            if (42 <= len(clause) <= 390
                    and re.search(r"\b(?:shortages?|missing (?:items?|linen|pieces?)|discrepanc\w*|shortfalls?)\b", clause, re.I)
                    and re.search(r"\b(?:report|notify|tell|inform|communicate)\w*\b", clause, re.I)
                    and re.search(r"\b(?:we|us|our)\b", clause, re.I)
                    and re.search(r"\b(?:correct|replace|redeliver|count|next (?:scheduled )?(?:route|visit|delivery))\w*\b", clause, re.I)
                    and not re.search(r"\b(?:for example|hypothetical|template|we recommend)\b", clause, re.I)):
                return "delivery_shortage_response"
        return ""
    if kind == "group_seat_release_terms":
        for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            clause = " ".join(sentence.split())
            if (36 <= len(clause) <= 430
                    and re.search(r"\b(?:deposit|payment|balance|final count|head ?count)\b", clause, re.I)
                    and re.search(r"\b(?:deadline|due (?:date|by)|not (?:received|paid)|or the seats|without (?:prior )?arrangements)\b", clause, re.I)
                    and re.search(r"\b(?:seats?\b[^.!?]{0,70}\b(?:released?|returned|forfeited)|releas\w* (?:the |all |your )?(?:hold on )?(?:held |remaining )?seats?)\b", clause, re.I)
                    and not re.search(r"\b(?:for example|hypothetical|refunds? only|will call|software)\b", clause, re.I)):
                return "group_seat_release_clause"
        return ""
    if kind == "equipment_service_materials":
        return "equipment_model_material_rule" if equipment_service_material_passage(text) else ""
    if kind == "fabrication_quote_intake":
        for paragraph in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            clause = " ".join(paragraph.split())
            if (32 <= len(clause) <= 580 and re.search(r"\b(?:quot\w*|rfqs?)\b", clause, re.I)
                    and re.search(r"\bdrawing\w*\b", clause, re.I) and re.search(r"\brevision\w*\b", clause, re.I)
                    and re.search(r"\b(?:before quot\w*|quot\w* (?:is |are )?(?:built|prepared|based)|"
                                  r"send\b.{0,70}\bdrawing\b|(?:must|required|we confirm|we review)\b)", clause, re.I)
                    and not re.search(r"\b(?:after (?:the |your )?(?:order|quot\w*)|for production release|"
                                      r"for example|suggested|could|may wish|template)\b", clause, re.I)):
                return "fabrication_quote_revision_rule"
        return ""
    if kind == "transcript_delivery_pricing":
        standard, rush = transcript_delivery_price_passages(text)
        return "transcript_rush_tier" if rush else "transcript_standard_delivery" if standard else ""
    if kind == "facility_hourly_cancellation":
        rules, prices = hourly_cancellation_passages(text)
        return "facility_hourly_cancellation_clause" if rules else "facility_hourly_scope" if prices else ""
    if kind in {"facility_insurance_intake", "facility_assisted_session"}:
        if kind == "facility_assisted_session" and assisted_rate_table_passages(text):
            return "facility_assisted_session_clause"
        scope = ""
        for part in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            clause = " ".join(part.split())
            if re.search(r"\bhourly\b", query, re.I) and 16 <= len(clause) <= 380 and re.search(
                r"\b(?:hourly (?:studio )?(?:rentals?|bookings?|sessions?)|hourly (?:studio|rental|booking) rates?"
                r"|(?:rent|book)\w*[^.!?]{0,45}\b(?:by the hour|in (?:one|1)(?:\s*\(1\))?[- ]+hour increments)"
                r"|(?:studio|booking|rental) rates?[^.!?]{0,45}\bper hour|(?:full[- ]day|day[- ]rate) (?:rental|booking)s? only)\b",
                clause, re.I,
            ) and not re.search(r"\b(?:overtime|overage|prevailing hourly rate|beyond (?:the|your)|past (?:the|your))\b", clause, re.I) and (
                re.search(r"\bevents?\b", query, re.I) or not re.search(
                    r"\b(?:hourly (?:rental|studio|booking) rates? for events?|(?:only|exclusively) for events?)\b", clause, re.I,
                )
            ):
                scope = "facility_hourly_scope"
            if (not 28 <= len(clause) <= 380 or not clause.endswith(".")
                    or re.search(r"\b(?:should|could|might|example|optional|typically|most studios|may require)\b", clause, re.I)):
                continue
            if kind == "facility_insurance_intake":
                if (re.search(r"\b(?:certificates? of (?:liability )?insurance|(?:liability )?insurance certificates?|cois?)\b", clause, re.I)
                        and re.search(r"\b(?:studios?|renter\w*|rentals?|bookings?|sessions?|produc(?:ers?|tions?)|shoots?)\b", clause, re.I)
                        and re.search(r"\b(?:(?:must|shall) (?:provide|submit|send|supply|have|be received)|is required|are required|we require|required for|responsible for providing)\b", clause, re.I)
                        and not re.search(r"\b(?:not required|no requirement|we provide|we can provide)\b", clause, re.I)):
                    return "facility_insurance_intake_clause"
            elif (re.search(r"\b(?:engineer\w*|technicians?|staffed|assisted|studio staff)\b", clause, re.I)
                  and re.search(r"\b(?:sessions?|bookings?|rentals?|recording time|studio (?:rates?|pricing))\b", clause, re.I)
                  and re.search(r"\b(?:minimum|at least)\b", clause, re.I)
                  and (re.search(r"\b(?:\d+(?:\.\d+)?|one|two|three|four|half)\s*[- ]?\s*(?:minutes?|hours?|hrs?)\b", clause, re.I)
                       or re.search(r"\b(?:no|without a) minimum\b(?!\s+(?:(?:booking|session|rental)\s+)?(?:price|spend|charge|age|fee|value))", clause, re.I))
                  and not re.search(r"\b(?:not required|recommended|(?:to|for)\s+(?:set[ -]?up|teardown|prepar\w*|clean\w*))\b", clause, re.I)):
                return "facility_assisted_session_clause"
        return scope
    if kind in {"facility_access_conditions", "facility_reservation_conditions", "facility_use_window", "facility_cancellation_terms"}:
        for part in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            clause = " ".join(part.split())
            if (not 32 <= len(clause) <= 420 or not clause.endswith(".")
                    or re.search(r"\b(?:template|for example|generally|typically|may vary|may be able|could|"
                                 r"software|your payment details|automatic billing)\b", clause, re.I)
                    or not re.search(r"\b(?:will|must|require\w*|cannot|may not|only|not (?:allowed|eligible))\b", clause, re.I)
                    or not re.search(r"\b(?:after|before|within|without|unless|if|when|until|prior to|no later than)\b", clause, re.I)):
                continue
            if kind == "facility_access_conditions":
                if (re.search(r"\b(?:access|approv\w*|reserv\w*|book\w*)\b", clause, re.I)
                        and re.search(r"\b(?:orientation|train\w*|supervis\w*|waiver|sign[- ]off|members?|first day)\b", clause, re.I)):
                    return "facility_access_clause"
            elif (kind != "facility_use_window"
                  and re.search(r"\b(?:cancell?ation\w*|cancell?ed|no[- ]shows?|re[- ]?schedul\w*)\b", clause, re.I)
                  and re.search(r"\b(?:charges?|charged|fees?|refund\w*|credit\w*|re[- ]?schedul\w*)\b", clause, re.I)):
                return "facility_cancellation_clause"
            elif (kind != "facility_cancellation_terms"
                  and re.search(r"\b(?:load[- ]?(?:in|out)|set[- ]?up|pack[- ]?(?:up|down)|tear[- ]?down|clean[- ]?up|"
                            r"turnover|turnaround|buffer)\b", clause, re.I)
                  and re.search(r"\b(?:booking|reservation|rental|session|time slot|setup window)\b", clause, re.I)):
                return "facility_turnover_clause"
    if kind in {"auction_pickup_payment", "kitchen_use_intake"}:
        first, second = (_PAID, _PICKUP_OR_RELEASE) if kind == "auction_pickup_payment" else (_ACCESS_RECORD, _KITCHEN_USE)
        for paragraph in re.split(r"\n\s*\n|\[Page \d+\]", text):
            sentences = re.split(r"(?<=[.!?])\s+", " ".join(paragraph.split()))
            for index, sentence in enumerate(sentences):
                if not _BEFORE_ACCESS.search(sentence) or not second.search(sentence) or sentence.endswith("?"):
                    continue
                if not re.search(r"\b(?:must|shall|required|responsib\w*|only|may not|cannot|will (?:not |be )?(?:issue\w*|release\w*|grant\w*|allow\w*)|we will need (?:a copy|proof))\b", sentence, re.I):
                    continue
                if (kind == "auction_pickup_payment" and re.search(r"\b(?:storage|late|parking|loading|transport|restocking) fees?\b", sentence, re.I)
                        and not re.search(r"\b(?:auction payment|winning bid|purchase price|sale proceeds|bidder(?:'s)? payment)\b", sentence, re.I)):
                    continue
                if re.search(r"\b(?:following (?:the )?(?:pickup|collection|release|kitchen use)|(?:do|does) not (?:need|require)|"
                             r"not required|no proof (?:is )?required|optional|most (?:operators|kitchens|auction\w*)|"
                             r"usually|generally|may vary)\b", sentence, re.I):
                    continue
                if (before := re.search(r"\b(?:before|prior to)\b", sentence, re.I)) and not second.search(sentence[before.end():]):
                    continue
                if (after := re.search(r"\b(?:only after|until)\b", sentence, re.I)) and (
                    not second.search(sentence[:after.start()]) or not first.search(sentence[after.end():])
                ):
                    continue
                if not first.search(sentence) and not re.search(
                    r"\b(?:following (?:such |that )?confirmation|following such (?:review|approval)|(?:those|these) documents (?:are|have been) approved)\b",
                    sentence, re.I,
                ):
                    continue
                for quote in (sentence, f"{sentences[index - 1]} {sentence}" if index else ""):
                    if (30 <= len(quote) <= 440 and first.search(quote)
                            and not re.search(r"\b(?:for example|template|typically|we recommend|would allow)\b", quote, re.I)):
                        return kind + "_rule"
    if kind == "installation_site_release" and installation_release_passage(text, query=query):
        return "installation_site_release_clause"
    if kind == "class_makeup_eligibility":
        for part in re.split(r"(?<=[.!?])\s+|\n+|\s+[·•*]\s+", text):
            quote = " ".join(part.split())
            if (24 <= len(quote) <= 350 and not quote.endswith("?")
                    and _MAKEUP.search(quote) and _MAKEUP_RULE.search(quote) and _MAKEUP_CONDITION.search(quote)
                    and not re.search(r"\b(?:example|schools vary|typically|some schools|might|might be)\b", quote, re.I)):
                return "class_makeup_eligibility_rule"
    if kind == "production_proof_approval":
        for row in text.splitlines():
            quote = " ".join(row.split())
            if (len(quote) <= 420 and _PROOF_TIMING_ROW.search(quote)
                    and not re.search(r"\b(?:example|template|typical(?:ly)?|on average)\b", quote, re.I)):
                return "production_proof_release_sequence"
        for part in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            quote = " ".join(part.split())
            if (not 26 <= len(quote) <= 420 or quote.endswith("?")
                    or not (_PRODUCTION.search(quote) and _PROOF_DECISION.search(quote))
                    or re.search(r"\b(?:example|template|we recommend|best practice|usually|could|might)\b", quote, re.I)):
                continue
            if _PROOF_REVIEW_OFFER.search(quote):
                return "production_proof_release_sequence"
            binding_mockup = bool(re.search(r"\b(?:embroidery|embroiderers?|stitching)\b", query, re.I)
                                  and re.search(r"\b(?:the|your|final) mockup\b", quote, re.I)
                                  and re.search(r"\b(?:only|must|required|(?:will|does) not)\b", quote, re.I))
            if (_PROOF.search(quote) or re.search(r"\b(?:your|the) proof\b", quote, re.I) or binding_mockup) and _BEFORE_PRODUCTION.search(quote):
                return "production_proof_release_sequence"
    if kind == "garment_preservation_pricing":
        for part in re.split(r"(?<=[.!?])\s+|\n+|\s+[·•*]\s+", text):
            quote = " ".join(part.strip(" *").split())
            if not (20 <= len(quote) <= 360 and _GARMENT_WORK.search(quote)) or quote.endswith("?"):
                continue
            if re.search(r"\b(?:example|typically|average|we recommend|might want|not included in)\b", quote, re.I):
                continue
            if re.search(r"\b(?:no (?:extra |additional |separate )?charge|(?:is|are) (?:also )?included|included (?:in|with)|at no extra cost)\b", quote, re.I):
                return "garment_preservation_included"
            if re.search(r"\b(?:can cost more|costs? extra|additional (?:charge|cost|fee)|extra (?:charge|cost|fee)|surcharge)\b", quote, re.I):
                return "garment_preservation_extra"
    if kind == "service_prep_pricing":
        # A single table row may use a separate cell for the quoted amount.
        # Never join separate items only to make a condition and fee align.
        for part in re.split(r"(?<=[.!?])\s+|\n+|\s+[·•*]\s+", text):
            quote = " ".join(part.split())
            if (not 20 <= len(quote) <= 520
                    or re.search(r"\b(?:for example|illustrative|typical|sample|template|hypothetical|average market)\b", quote, re.I)):
                continue
            amount = r"[$£€]\s*(?:[1-9]\d*(?:[.,]\d+)?|0[.,]\d*[1-9]\d*)\b"
            if (not quote.endswith("?") and _SERVICE_PREP.search(quote)
                    and re.search(r"\b(?:our (?:prices?|rates?|quotes?|(?:standard|base) (?:service|price|rate|quote)) include\w*|"
                                  r"included (?:as standard )?in our [^.!?]{0,45}\b(?:price|rate|quote|service))\b", quote, re.I)
                    and not re.search(r"\b(?:might|typically|do not include|not included|if you choose)\b", quote, re.I)):
                return "service_preparation_included"
            if (_SERVICE_PREP.search(quote) and (_PREP_PRICE.search(quote) or re.search(amount, quote))
                    and not re.search(r"\b(?:no (?:separate |additional |extra )?(?:fee|cost|charge)|included (?:at no charge|in the (?:base|standard) rate))\b", quote, re.I)
                    and re.search(r"\b(?:per(?:\s+[\d,]+)?\s+(?:page|sheet|item|unit|hour|batch|document)s?|"
                                  r"each|if required|when required|separately|additional|extra|not included)\b", quote, re.I)
                    and (re.search(amount + r"|\b[1-9]\d*[.,]\d+\b", quote)
                         or re.search(r"\b(?:charged|billed|priced) (?:separately|in addition)\b", quote, re.I))):
                return "service_preparation_charge"
            if (_PREP_PRICE.search(quote) and re.search(r"\b(?:subject to review|may be revised|may be adjusted|new quote required)\b", quote, re.I)
                    and re.search(r"\b(?:scope|volume)\b", quote, re.I)
                    and re.search(r"\b(?:if|when|upon)\b[^.!?]{0,85}\bchang\w*\b", quote, re.I)):
                return "service_scope_price_review"
            if (re.search(r"\b(?:shall|will|agrees to)\s+(?:provide|perform)\b[^.!?]{0,80}\b(?:scanning|digitization|digitisation) services\b", quote, re.I)
                    and re.search(r"\b(?:documents?|archiv\w*|records?)\b", quote, re.I)):
                return "service_pricing_scope_context"
    if kind in {"measured_range_flags", "rental_deposit_disposition"}:
        for sentence in re.split(r"(?<=[.!?])\s+|\|", text):
            if re.search(r"\b(?:for example|template|hypothetical|recommend|could|typically|coming soon|not supported)\b", sentence, re.I):
                continue
            if (kind == "measured_range_flags"
                    and re.search(r"\b(?:water testing|measure\w*|parameters?|readings?|sensor\w*)\b", sentence, re.I)
                    and re.search(r"\b(?:targets?|limits?|thresholds?|ranges?)\b", sentence, re.I)
                    and re.search(r"\b(?:flags?|flagging|alerts?|warning\w*|notifications?)\b", sentence, re.I)
                    and re.search(r"\b(?:out[- ]of[- ]range|outside|beyond|exceed\w*|above|below|breach\w*)\b", sentence, re.I)
                    and not re.search(r"\b(?:no|not|never|doesn't)\b[^.!?]{0,20}\b(?:flags?|flagging|alerts?|warning\w*)\b", sentence, re.I)):
                return "documented_range_flag"
            if (kind == "rental_deposit_disposition"
                    and re.search(r"[.!?][\"'”’)]*\s*$", sentence)
                    and re.search(r"\b(?:security )?deposits?\b", sentence, re.I)
                    and re.search(r"\b(?:unless|only if|only when|if|in case of|where|when)\b", sentence, re.I)
                    and re.search(r"\b(?:damage\w*|lost|missing|cleaning|replacement)\b", sentence, re.I)
                    and re.search(r"\b(?:charged|deduct\w*|retain\w*|withheld|withhold\w*)\b", sentence, re.I)):
                return "rental_deposit_rule"
    if kind == "repair_diagnostic_terms":
        parts = re.split(r"(?<=[.!?])\s+|\n+|\|", text)
        for sentence in parts:
            if (not re.search(r"\b(?:diagnostic fee|bench fee|deposit|assessment fee)\b", sentence, re.I)
                    or not re.search(r"\b(?:repairs?|work|estimates?)\b", sentence, re.I)
                    or re.search(r"\b(?:for example|template|hypothetical|recommend|could|typically)\b", sentence, re.I)):
                continue
            declined = re.search(r"\b(?:declin\w*|do(?:es)? not (?:wish to |choose to )?proceed|"
                                 r"don['’]t (?:wish to |choose to )?proceed|not (?:to )?proceed)\b", sentence, re.I)
            if declined and re.search(r"\b(?:kept|retained|charged|non[- ]?refundable|still due)\b", sentence, re.I):
                return "repair_diagnostic_decline"
            if (not declined and (re.search(r"\b(?:proceed|approve\w*|accept\w*|go ahead|authori[sz]\w*)\b", sentence, re.I)
                    or re.search(r"\b(?:final (?:cost|bill|invoice) (?:of|for) repairs?|toward (?:your |the )?repair (?:cost|bill|invoice))\b", sentence, re.I))
                    and not re.search(r"\b(?:not|never)\s+(?:be\s+)?(?:credited|deducted|applied)\b", sentence, re.I)
                    and re.search(r"\b(?:credit\w*|deduct\w*|applied|appl(?:y|ies))\b[^.!?]{0,90}\b(?:bill|invoice|total|cost|price)\b",
                                  sentence, re.I)):
                return "repair_diagnostic_credit"
    """A query-specific passage worth retaining verbatim for downstream review."""
    text = " ".join(text.split())
    if kind == "operator_project_case":
        if (re.search(r"\b(?:client|customer|operator|technician|crew|project|we|our team)\b", text, re.I)
                and re.search(r"\b(?:evaluated|inspected|tested|assessed|measured|documented|recorded|determined)\b", text, re.I)
                and re.search(r"\b(?:approved|declined|rejected|accepted|issued|agreed|placed an order|moved forward|decided|proceeded|completed)\b", text, re.I)
                and not re.search(r"\b(?:for example|hypothetical|typical(?:ly)?|if you|can help)\b", text, re.I)):
            return "operator_recorded_case"
    if kind == "municipal_permit_requirements":
        subject = municipal_permit_subject(query) if query else ""
        applicability_only = bool(re.search(r"\bwhen required exemptions\b", query, re.I))
        for sentence in re.split(r"(?<=[.!?])\s+|\|", text):
            # Section headings often contain all the search keywords. Prefer
            # the actual decision rule, including the document it relies on.
            if (not applicability_only and re.search(r"\b(?:application|(?:permit |submittal )?package)\b", sentence, re.I)
                    and re.search(r"\b(?:checklist|standard plan|documentation requirements?)\b", sentence, re.I)
                    and re.search(r"\b(?:deemed|considered) complete\b|\b(?:accepted|eligible) for review\b", sentence, re.I)
                    and re.search(r"\b(?:satisf\w*|meets?|must include|only (?:if|when)|if all)\b", sentence, re.I)):
                return "municipal_completeness_gate"
            if (not applicability_only and re.search(r"\b(?:application|submittal|package)\b[^.!?]{0,50}\b(?:deemed )?incomplete\b", sentence, re.I)
                    and re.search(r"\b(?:written )?(?:correction notice|notice of (?:deficien\w+|incompleteness))\b", sentence, re.I)
                    and re.search(r"\b(?:resubmi\w*|deficien\w+|missing (?:information|document\w*))\b", sentence, re.I)):
                return "municipal_correction_notice"
            if (re.search(r"\bpermits?\b[^.!?]{0,90}\b(?:not required|required|exempt|must be obtained)\b|"
                          r"\b(?:requires?|must obtain)\b[^.!?]{0,50}\bpermits?\b", sentence, re.I)
                    and (not subject or re.search(rf"\b{re.escape(subject)}(?:e?s)?\b", sentence, re.I))
                    and re.search(r"\b(?:if|when|unless|except|as long as|at least|at most|more than|less than|not exceed\w*|greater than|"
                                  r"above grade|attached|detached|under \d|over \d|exceed\w*|"
                                  r"\d+\s+(?:inches|feet|met(?:ers|res))\s+or\s+(?:less|more)|"
                                  r"required to (?:enclose|add|install|alter|demolish|construct|relocate|connect|convert))\b", sentence, re.I)):
                return "municipal_permit_applicability"
    if (kind == "buyer_change_approval_terms" and re.search(r"\b(?:substitut\w*|alternate|chang\w*|deviat\w*|variance)\b", text, re.I)
            and re.search(r"\b(?:specifications?|designs?|goods|parts?|components?|materials?|items?|drawings?)\b", text, re.I)
            and re.search(r"\b(?:buyer|purchaser|customer)(?:['’]s)?\b", text, re.I)
            and re.search(r"\b(?:without|prior|advance|before|obtain)\b[^.!?]{0,85}\bwritten\s+(?:approv\w*|authori[sz]\w*|consent|acceptance)\b", text, re.I)
            and not re.search(r"\b(?:sample|example|template|typically|no approval required)\b", text, re.I)):
        return "buyer_written_change_approval"
    if kind == "shipment_claim_terms":
        no_context = re.search(r"\b(?:spot purchases?|retail orders?|local delivery|sample contracts?|template|typically|for example)\b", text, re.I)
        if not no_context and re.search(r"\b(?:quality|quantity|condition|defects?|damage)\b", text, re.I):
            if (re.search(r"\bclaims?\b", text, re.I) and re.search(r"\b(?:must|shall|required)\b", text, re.I)
                    and re.search(r"\bwithin\b[^.;!?]{0,65}\b(?:hours?|days?)\b", text, re.I)
                    and re.search(r"\b(?:cargo arrival|destination port|port of destination)\b", text, re.I)
                    and re.search(r"\b(?:in writing|written (?:notice|claims?|report|notification))\b", text, re.I)
                    and re.search(r"\b(?:notify|notified|notice|report|submit)\w*\b", text, re.I)):
                return "shipment_claim_arrival_notice"
            if (re.search(r"\b(?:pre[- ]shipment sample|cargo arrival|port of destination)\b", text, re.I)
                    and re.search(r"\bbuyer\b[^.;!?]{0,90}\b(?:reserves the right|shall|may|will)\b[^.;!?]{0,60}\b(?:claim|reject|notify)\b", text, re.I)
                    and re.search(r"\b(?:contract|sample)\b", text, re.I)):
                return "shipment_claim_baseline"
        if not no_context and re.search(r"\b(?:suppl\w*|buyer|seller|shipments?|export|documents?)\b", text, re.I) and (
            re.search(r"\b(?:export documents?|incoterms?|bill of lading|port of loading)\b", text, re.I)
            or re.search(r"\bseller\b[^.;!?]{0,45}\b(?:shall|must|is responsible|is liable)\b", text, re.I)
        ):
            return "shipment_contract_parties"
    if (kind == "purchase_quality_requirements" and re.search(r"\b(?:raw material|metal|mill|material test|chemical and physical test)\b", text, re.I)
            and re.search(r"\b(?:test (?:reports?|results?|certifications?)|mill certificates?)\b", text, re.I)
            and re.search(r"\b(?:must|shall|required)\b", text, re.I)
            and re.search(r"\bspecification\w*\b[^.!?]{0,55}\brevision\b", text, re.I)
            and (re.search(r"\b(?:heat|lot|batch) (?:number|identif\w*)\b", text, re.I)
                 or re.search(r"\b(?:lot|batch|heat)\b[^.!?]{0,80}\btraceable designation\b", text, re.I))
            and re.search(r"\b(?:purchase order|shipment|traceable)\b", text, re.I)
            and not re.search(r"\b(?:sample|example|illustrative|template|may include|do(?:es)? not require|not required)\b", text, re.I)):
        return "purchase_lot_traceability"
    if (kind == "publisher_audio_submission_check" and re.search(r"\b(?:audio|files?|tracks?)\b", text, re.I)
            and (re.search(r"\b(?:submission requirements|technical standards|RMS|peak levels?|bitrate|spacing|checks? for)\b", text, re.I)
                 and re.search(r"\b(?:checks?|analy[sz]\w*|measures?|assess\w*|feedback|flags?)\b", text, re.I)
                 or re.search(r"\bupload\b.+\b(?:report|feedback)\b.+\berrors?\b.+\bbefore (?:submitting|submission)\b", text, re.I))):
        return "publisher_audio_check_scope"
    if (kind == "carrier_delivery_exception" and re.search(r"\b(?:damage\w*)\b", text, re.I)
            and re.search(r"\b(?:delivery receipt|delivery record|proof of delivery)\b", text, re.I)
            and re.search(r"\b(?:write|note|describe|record|document|annotate)\b", text, re.I)):
        return "carrier_damage_notation"
    if (kind == "venue_access_terms" and re.search(r"\b(?:set[- ]?up|load[- ]?(?:in|out)|early access|deliveries|access to (?:the |our )?(?:event|venue|rental) space)\b", text, re.I)
            and re.search(r"\b(?:contracted (?:event |rental )?(?:start|end|time|hours?|period)|(?:approved|designated|scheduled|agreed upon) (?:arrival |access |load[- ]?in |set[- ]?up )?(?:times?|hours?|windows?)|"
                          r"rental (?:time|hours|period)|event (?:start|access hours)|before (?:the )?event|hours? prior|[0-2]?\d(?::[0-5]\d)?\s*[ap]\.?m\.?)\b", text, re.I)
            and re.search(r"\b(?:must|shall|only|may (?:begin|not)|do not|cannot|no earlier than|have access|allowed|permitted|required|unless)\b", text, re.I)):
        return ("venue_vendor_access_condition" if re.search(r"\b(?:event vendors?|outside vendors?|third[- ]party vendors?)\b", text, re.I)
                else "venue_access_condition")
    if (kind == "event_weather" and re.search(r"\b(?:weather|storm|rain|closure)\b", text, re.I)
            and re.search(r"\b(?:cancel\w*|clos\w*)\b", text, re.I) and re.search(r"\b(?:refunds?|credits?|vendor fees|booth fees)\b", text, re.I)
            and re.search(r"\b(?:organizers?|market (?:staff|management|manager)|we cancel|closed by|canceled by|cancelled by|"
                          r"(?:director|committee).{0,65}decide)\b", text, re.I)):
        return "event_closure_fees"
    if (kind == "calibration_certificate" and re.search(r"\b(?:as[- ]found|as[- ]left)\b", text, re.I)
            and re.search(r"\b(?:calibration|calibrated|out[- ]of[- ]tolerance)\b", text, re.I)
            and re.search(r"\b(?:certificates?|record(?:ed|s)?|report(?:ed|s)?)\b", text, re.I)):
        return "calibration_exception"
    if kind == "calibration_scope":
        if re.search(r"\bscope of accreditation\b", text, re.I):
            return "accreditation_heading"
        if (re.search(r"\b(?:measurement capability|measurement range|ranges? indicated|calibration and measurement)\b", text, re.I)
                and re.search(r"\b(?:calibration|uncertaint\w*|parameter|instrument)\b", text, re.I)):
            return "calibration_capability"
    if kind == "service_pricing":
        rate = bool(re.search(r"(?:[$€£]\s*\d|\b\d+(?:[.,]\d+)?\s*%)", text))
        unit = bool(re.search(r"\b(?:per page|transcript pages?)\b|/\s*page\b", text, re.I))
        event = bool(re.search(r"\b(?:appearance fee|reporter.{0,18}(?:time|hours?)|sitting fee|all parties remote)\b", text, re.I))
        expedite = bool(re.search(r"\b(?:expedit\w*|turnaround|(?:same|next|two|three|four|five|six)[- ]day|faster delivery)\b", text, re.I))
        if re.search(r"\bdeposition (?:appearance|page rates?|transcript|rate sheet)\b", text, re.I) and (
            rate or event or unit or re.fullmatch(r"\s*(?:#+\s*)?deposition (?:page rates?|rate sheet)\s*:?\s*", text, re.I)
        ):
            return "pricing_scope"
        if rate and expedite:
            return "turnaround_rate"
        if unit and event:
            return "price_components"
        if rate and event:
            return "appearance"
        if rate and unit:
            return "page_rate"
    if kind == "plan_takeoff":
        if (re.search(r"\b(?:blueprints?|pdfs?|site plans?|architectural drawings?)\b", text, re.I)
                and re.search(r"\b(?:count\w*|detect\w*|measur\w*)\b", text, re.I)):
            return "plan_measurement"
        if re.search(r"\b(?:estimating aids? only|field verification|(?:verify|verification).{0,40}(?:counts?|measurements?)|"
                     r"may not reflect (?:actual )?on.the.ground conditions)\b", text, re.I):
            return "measurement_limit"
    if kind == "issuer_bid" and re.search(
        r"\b(?:must|shall|required|manage all|maintain|no parking|before opening)\b", text, re.I,
    ) and re.search(r"\b(?:traffic control|drying time|cur(?:e|ing) (?:time|window)|closures?|reopening|marking paint|site access)\b", text, re.I):
        return "bid_constraint"
    if (kind == "accessibility_standard"
            and re.search(r"\b(?:each parking (?:facility|structure)|separately for each|not based on the total|"
                          r"(?:combined|total) (?:number|count) of parking spaces)\b", text, re.I)
            and re.search(r"\b(?:parking spaces?|accessible spaces?|minimum number)\b", text, re.I)
            and re.search(r"\b(?:must|shall|required)\b", text, re.I)):
        return "authority_scope"
    return ""
