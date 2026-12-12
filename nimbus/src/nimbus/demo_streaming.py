"""Démonstration de la déduplication et de la fermeture des fenêtres."""

from nimbus.bd3_streaming import Event, flush, process


def main() -> None:
    first = Event("a", "BREST", 0, 10.0)
    events = (first, Event("b", "BREST", 1, 14.0), first, Event("c", "BREST", 2, 18.0))
    state, closed = process(events, size=2, max_delay=0)
    state, remaining = flush(state, size=2)
    for window in (*closed, *remaining):
        print(f"{window.station} [{window.start}, {window.end}) : "
              f"{window.stats.n} relevé(s), moyenne {window.stats.average:.1f} °C")
    print(f"{state.duplicates} doublon(s), {state.delays} événement(s) en retard")


if __name__ == "__main__":
    main()
