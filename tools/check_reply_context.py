"""Check real local reply models on an ambiguous follow-up. Pass --long to exercise compaction."""
import argparse
from time import perf_counter

from translatephone.models import Models


def history(school, long_call):
    dialogue = [
        ("Собеседник", "Es geht um die Finanzierung Ihres B2-Kurses."),
        ("Я", f"Ich habe die Sprachschule {school} gewählt."),
        ("Собеседник", "Den Kostenplan können Sie über das Portal einreichen."),
        ("Я", "Danke für die Information."),
        ("Собеседник", "Nach Eingang prüfen wir den Antrag."),
        ("Я", "Verstehe."),
        ("Собеседник", "Unsere Entscheidung erhalten Sie schriftlich."),
        ("Я", "Gut, dann warte ich auf Ihren Brief."),
        ("Собеседник", "Ich hätte noch eine Rückfrage zum Anfang des Gesprächs."),
    ]
    if long_call:
        dialogue.extend(("Собеседник", f"Es folgt Abschnitt {i} zur Prüfung des Antrags. "
                         "Die Geschäftsstelle ist am Vormittag für alle Teilnehmenden erreichbar. "
                         "Wir schicken nach Eingang der Unterlagen eine schriftliche Bestätigung.")
                        for i in range(1, 246))
    return [{"role": role, "original": line} for role, line in dialogue]


def check(models, school, long_call=False):
    turns = history(school, long_call)
    started = perf_counter()
    choices = models.suggest("", turns, "Welche Sprachschule hatten Sie dafür gewählt?",
                             "Какую языковую школу вы для этого выбрали?")
    duration = perf_counter() - started
    print(f"{len(turns)} реплик, {duration:.2f} с, {school}", flush=True)
    for de, ru in choices:
        print(f"  {de}  —  {ru}", flush=True)
    if len({de for de, ru in choices if ru}) != 3 or not any(school in de for de, _ in choices):
        raise AssertionError("Ожидались три варианта с переводом и правильная школа в одном из них.")
    if long_call and not models._dialogue_memory.checkpoint[0]:
        raise AssertionError("История не проверила путь с конспектом.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    models = Models()
    try:
        for school in ("Sonnenbogen", "Abendrot"):
            check(models, school)
        if args.long:
            check(models, "Nordlicht", long_call=True)
    finally:
        models.close()
