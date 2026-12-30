from __future__ import annotations

from vaahan.schema import (
    Category,
    Intent,
    IssueType,
    LanguageMix,
    PaymentMethod,
    Resolution,
    Sentiment,
    Urgency,
)

# Canonical route hierarchy for SETU schema v2.1:
# Maps (intent, category) -> tuple of valid issue_types (None allowed for praise).
COMMERCE_ROUTES: tuple[tuple[Intent, Category | None, tuple[IssueType | None, ...]], ...] = (
    (
        Intent.COMPLAINT,
        Category.ORDERS,
        (IssueType.DELIVERY_DELAYED, IssueType.ORDER_CANCELLED, IssueType.WRONG_ADDRESS),
    ),
    (
        Intent.COMPLAINT,
        Category.PAYMENTS,
        (
            IssueType.WALLET_ISSUE,
            IssueType.PAYMENT_TIMEOUT,
            IssueType.COD_ISSUE,
            IssueType.EMI_ISSUE,
            IssueType.CARD_CHARGED_TWICE,
            IssueType.UPI_FAILED,
        ),
    ),
    (
        Intent.COMPLAINT,
        Category.PRODUCTS,
        (
            IssueType.WARRANTY_ISSUE,
            IssueType.PRODUCT_DEFECTIVE,
            IssueType.INSTALLATION_ISSUE,
            IssueType.FAKE_PRODUCT,
            IssueType.MISSING_ACCESSORIES,
        ),
    ),
    (
        Intent.COMPLAINT,
        Category.RETURNS,
        (
            IssueType.EXCHANGE_REQUEST,
            IssueType.REPLACEMENT_REQUEST,
            IssueType.RETURN_PICKUP,
            IssueType.DAMAGED_PRODUCT,
            IssueType.WRONG_SIZE,
        ),
    ),
    (
        Intent.COMPLAINT,
        Category.ACCOUNT,
        (
            IssueType.ADDRESS_UPDATE,
            IssueType.PHONE_NUMBER_UPDATE,
            IssueType.PROFILE_UPDATE,
            IssueType.LOGIN_ISSUE,
            IssueType.OTP_ISSUE,
            IssueType.EMAIL_UPDATE,
        ),
    ),
    (
        Intent.COMPLAINT,
        Category.OFFERS,
        (IssueType.CASHBACK_ISSUE,),
    ),
    (
        Intent.ORDER_INQUIRY,
        Category.ORDERS,
        (IssueType.ORDER_STATUS, IssueType.TRACK_PACKAGE, IssueType.EXPECTED_DELIVERY),
    ),
    (
        Intent.REFUND_REQUEST,
        Category.REFUNDS,
        (
            IssueType.REFUND_STATUS,
            IssueType.REFUND_FAILED,
            IssueType.MONEY_NOT_CREDITED,
            IssueType.REFUND_PENDING,
            IssueType.PARTIAL_REFUND,
        ),
    ),
    (
        Intent.NEGOTIATING,
        Category.OFFERS,
        (
            IssueType.NEGOTIATION,
            IssueType.DISCOUNT_REQUEST,
            IssueType.COUPON_REQUEST,
            IssueType.PRICE_MATCH,
        ),
    ),
    (Intent.PRAISE, Category.ORDERS, (None,)),
    (Intent.PRAISE, Category.PRODUCTS, (None,)),
    (Intent.PRAISE, Category.REFUNDS, (None,)),
    (Intent.PRAISE, None, (None,)),
)

SPAM_ISSUES: tuple[IssueType, ...] = (
    IssueType.EARN_MONEY,
    IssueType.CLICK_LINK,
    IssueType.CALL_NOW,
)

OOD_ISSUES: tuple[IssueType, ...] = (
    IssueType.TRANSLATE_REQUEST,
    IssueType.SPORTS_SCORE,
    IssueType.RECIPE_QUERY,
    IssueType.JOKE_REQUEST,
    IssueType.WEATHER_QUERY,
)


def _gbnf_json_string(value: str) -> str:
    """Return a GBNF terminal matching the exact JSON-encoded string literal."""
    return f'"\\"{value}\\""'


def _gbnf_enum(values: tuple[str | None, ...]) -> str:
    parts = ['"null"' if v is None else _gbnf_json_string(v) for v in values]
    return " | ".join(parts)


def build_setu_grammar(*, strict_routes: bool = True) -> str:
    """Build a llama.cpp GBNF grammar enforcing the 10-field SETU JSON contract.

    When strict_routes is True (default), the grammar also enforces the exact
    (intent, category, issue_type) taxonomy hierarchy in addition to all enum
    domains, key order, bounded entity strings, and spam/OOD entity nullability.
    """
    if strict_routes:
        commerce_route_rules = []
        for idx, (intent, category, issues) in enumerate(COMMERCE_ROUTES):
            cat_tok = '"null"' if category is None else _gbnf_json_string(category.value)
            issue_tok = _gbnf_enum(tuple(i.value if i is not None else None for i in issues))
            rule_name = f"route-{idx}"
            commerce_route_rules.append(
                f'{rule_name} ::= "\\"intent\\":\\"{intent.value}\\",\\"category\\":" '
                f'{cat_tok} ",\\"issue_type\\":" ({issue_tok})'
            )
        commerce_route_expr = " | ".join(f"route-{idx}" for idx in range(len(COMMERCE_ROUTES)))
        spam_issue_expr = _gbnf_enum(tuple(i.value for i in SPAM_ISSUES))
        ood_issue_expr = _gbnf_enum(tuple(i.value for i in OOD_ISSUES))
    else:
        commerce_intents = _gbnf_enum(
            tuple(i.value for i in Intent if i not in {Intent.SPAM, Intent.OUT_OF_DOMAIN})
        )
        commerce_categories = _gbnf_enum(
            (
                None,
                *(c.value for c in Category if c not in {Category.SPAM, Category.OOD}),
            )
        )
        all_issues = _gbnf_enum((None, *(i.value for i in IssueType)))
        commerce_route_rules = [
            f'route-any ::= "\\"intent\\":" ({commerce_intents}) '
            f'",\\"category\\":" ({commerce_categories}) '
            f'",\\"issue_type\\":" ({all_issues})'
        ]
        commerce_route_expr = "route-any"
        spam_issue_expr = all_issues
        ood_issue_expr = all_issues

    urgency_expr = _gbnf_enum(tuple(u.value for u in Urgency))
    sentiment_expr = _gbnf_enum(tuple(s.value for s in Sentiment))
    language_mix_expr = _gbnf_enum(tuple(lm.value for lm in LanguageMix))
    payment_expr = _gbnf_enum((None, *(p.value for p in PaymentMethod)))
    resolution_expr = _gbnf_enum(tuple(r.value for r in Resolution))

    lines = [
        "root ::= commerce-record | spam-record | ood-record",
        (
            'commerce-record ::= "{" commerce-route "," context-fields "," '
            'commerce-entities "," resolution-field "}"'
        ),
        (
            'spam-record ::= "{\\"intent\\":\\"spam\\",\\"category\\":\\"spam\\",'
            '\\"issue_type\\":" spam-issue "," context-fields '
            '",\\"order_id\\":null,\\"product_name\\":null,\\"payment_method\\":null,'
            '\\"resolution_requested\\":\\"none\\"}"'
        ),
        (
            'ood-record ::= "{\\"intent\\":\\"out_of_domain\\",\\"category\\":\\"ood\\",'
            '\\"issue_type\\":" ood-issue "," context-fields '
            '",\\"order_id\\":null,\\"product_name\\":null,\\"payment_method\\":null,'
            '\\"resolution_requested\\":\\"none\\"}"'
        ),
        f"commerce-route ::= {commerce_route_expr}",
        *commerce_route_rules,
        f"spam-issue ::= {spam_issue_expr}",
        f"ood-issue ::= {ood_issue_expr}",
        (
            'context-fields ::= "\\"urgency\\":" urgency ",\\"sentiment\\":" sentiment '
            '",\\"language_mix\\":" language-mix'
        ),
        f"urgency ::= {urgency_expr}",
        f"sentiment ::= {sentiment_expr}",
        f"language-mix ::= {language_mix_expr}",
        (
            'commerce-entities ::= "\\"order_id\\":" nullable-entity '
            '",\\"product_name\\":" nullable-entity '
            '",\\"payment_method\\":" payment-method'
        ),
        f"payment-method ::= {payment_expr}",
        'resolution-field ::= "\\"resolution_requested\\":" resolution',
        f"resolution ::= {resolution_expr}",
        'nullable-entity ::= "null" | entity-string',
        'entity-string ::= "\\"" entity-char{1,80} "\\""',
        'entity-char ::= [^"\\\\\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4})',
    ]
    return "\n".join(lines) + "\n"


SETU_GBNF_GRAMMAR: str = build_setu_grammar(strict_routes=True)
