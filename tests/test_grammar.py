from __future__ import annotations

from pathlib import Path

from vaahan.backends.llama_server import LlamaServerBackend
from vaahan.config import Settings
from vaahan.grammar import (
    COMMERCE_ROUTES,
    OOD_ISSUES,
    SETU_GBNF_GRAMMAR,
    SPAM_ISSUES,
    build_setu_grammar,
)
from vaahan.manifest import ReleaseManifest
from vaahan.schema import (
    Category,
    Intent,
    IssueType,
    LanguageMix,
    PaymentMethod,
    Resolution,
    Sentiment,
    SetuOutput,
    Urgency,
)


def test_grammar_covers_every_schema_enum_and_valid_route() -> None:
    covered_issues: set[IssueType] = set(SPAM_ISSUES) | set(OOD_ISSUES)
    covered_intents: set[Intent] = {Intent.SPAM, Intent.OUT_OF_DOMAIN}
    covered_categories: set[Category] = {Category.SPAM, Category.OOD}

    for intent, category, issues in COMMERCE_ROUTES:
        covered_intents.add(intent)
        if category is not None:
            covered_categories.add(category)
        for issue in issues:
            if issue is not None:
                covered_issues.add(issue)
            # Every grammar route must satisfy SetuOutput validation.
            SetuOutput.model_validate(
                {
                    "intent": intent.value,
                    "category": category.value if category is not None else None,
                    "issue_type": issue.value if issue is not None else None,
                    "urgency": Urgency.MEDIUM.value,
                    "sentiment": Sentiment.NEGATIVE.value,
                    "language_mix": LanguageMix.BALANCED.value,
                    "order_id": None,
                    "product_name": None,
                    "payment_method": None,
                    "resolution_requested": Resolution.NONE.value,
                }
            )

    assert covered_intents == set(Intent)
    assert covered_categories == set(Category)
    assert covered_issues == set(IssueType)

    for enum_cls in (Urgency, Sentiment, LanguageMix, PaymentMethod, Resolution):
        for member in enum_cls:
            assert f'\\"{member.value}\\"' in SETU_GBNF_GRAMMAR


def test_grammar_forces_null_entities_for_spam_and_ood() -> None:
    lines = dict(
        line.split(" ::= ", 1) for line in SETU_GBNF_GRAMMAR.splitlines() if " ::= " in line
    )
    assert (
        '\\"order_id\\":null,\\"product_name\\":null,\\"payment_method\\":null'
        in lines["spam-record"]
    )
    assert (
        '\\"order_id\\":null,\\"product_name\\":null,\\"payment_method\\":null'
        in lines["ood-record"]
    )
    assert "route-0" in lines["commerce-route"]


def test_non_strict_grammar_builds_cleanly() -> None:
    relaxed = build_setu_grammar(strict_routes=False)
    assert "route-any ::=" in relaxed
    assert "spam-record ::=" in relaxed


def test_llama_backend_command_and_payload_reflect_runtime_flags(
    settings: Settings,
    manifest: ReleaseManifest,
) -> None:
    backend = LlamaServerBackend(settings, manifest)
    cmd = backend.build_command(Path("/tmp/model.gguf"), Path("/tmp/lora.gguf"))
    assert "--cont-batching" in cmd
    assert cmd[cmd.index("--parallel") + 1] == str(manifest.runtime.parallel)
    assert cmd[cmd.index("--ctx-size") + 1] == str(manifest.runtime.context_size)

    payload = backend.build_completion_payload("prompt", 180)
    assert payload["grammar"] == SETU_GBNF_GRAMMAR
    assert payload["cache_prompt"] is True

    unconstrained_settings = Settings(**{**settings.__dict__, "constrained_decoding": False})
    unconstrained = LlamaServerBackend(unconstrained_settings, manifest)
    assert "grammar" not in unconstrained.build_completion_payload("prompt", 180)
