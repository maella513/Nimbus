"""Vérifications complémentaires ; les tests du cours restent inchangés."""
import tracemalloc
from nimbus.datagen import generate_csv, generate_massive_lines
from nimbus.s05_errors import error_profile, load, rejection_counts, rejection_report, validate_stream, Success, Ok
from nimbus.s09_effects import execute, suspend


def test_rejection_report_and_profile_agree():
    text = generate_csv(seed=42)
    data = load(text)
    assert len(data.readings) == 1085
    report = rejection_report(data)
    assert len(report.splitlines()) == len(data.rejected)
    assert all(f'ligne {n} :' in report for n, _ in data.rejected)
    assert error_profile(iter(text.splitlines())) == rejection_counts(data)


def test_validation_is_lazy_and_accumulates_independent_errors():
    def lines():
        yield 'header'
        yield 'bad,ATLANTIS,10,50,1000,0,0'
        raise AssertionError('Lecture anticipée')
    first = next(validate_stream(lines()))
    assert len(first.errors) == 2


def test_error_profile_memory_on_73000_lines():
    tracemalloc.start()
    try:
        profile = error_profile(generate_massive_lines(seed=7, n_stations=20, n_days=3650))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert profile['station'] > 0
    assert peak < 4 * 1024 * 1024


def test_retry_is_stack_safe_and_does_not_run_during_construction():
    calls = []
    def flaky():
        calls.append(1)
        if len(calls) <= 2000:
            raise OSError('capteur indisponible')
        return 42
    effect = suspend(flaky).retry(2000)
    assert calls == []
    assert execute(effect) == Ok(42)
    assert len(calls) == 2001
