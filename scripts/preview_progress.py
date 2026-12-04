# -*- coding: utf-8 -*-
"""
preview_progress.py — Preview progress in the console and an ETA that counts the previews (issue 107).
Progreso de las previews en la consola y un ETA que cuenta las previews (issue 107).

While a preview is made the console showed nothing, sometimes for minutes. Now each denoising step
updates one line:
Mientras se hacía una preview la consola no se movía, a veces durante minutos. Ahora cada paso de
denoising actualiza una línea:

    Preview 1/2 | Denoising [██████████████░░░░░░] 25/35 | 71%

The bar goes before the numbers on purpose: the server reads "<n>/<total> [" as the training step.
La barra va antes de los números a propósito: el servidor lee "<n>/<total> [" como paso de entrenamiento.

s/it was already the training step alone; the ETA left out the previews, so with frequent previews it
fell short. Now it adds the previews still to come, at the average time a round of previews took:
s/it ya era solo el paso de entrenamiento; el ETA dejaba fuera las previews y, con previews frecuentes,
se quedaba corto. Ahora suma las previews que faltan, al tiempo medio que tardó una ronda:

    ETA 00:04:15 (incl. previews)

    for t in preview_progress.track(scheduler.timesteps):     # the preview's denoising loop
    preview_progress.label(preview_index, len(slots))          # before each preview of a round
    eta = PREVIEW_TIMER.eta(eta_s, t_step, step, TOTAL_STEPS, PREVIEW_EVERY)   # once per step
"""
import time

_label = (0, 1)


def label(index, count):
    """Which preview of the round comes next (index from 0): shown as "Preview 2/3"."""
    global _label
    _label = (int(index), max(1, int(count)))


def _line(done, total, what="Denoising"):
    from i18n import t
    pct = done / total if total else 1.0
    bar = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
    index, count = _label
    head = t("Preview {i}/{n}", i=index + 1, n=count) if count > 1 else t("Preview")
    return f"{head} | {t(what)} [{bar}] {done}/{total} | {pct * 100:.0f}%"


def track(steps, total=None, what="Denoising"):
    """Yields the steps and updates the progress line after each one (what: "Denoising" or "Generating")."""
    global _label
    if total is None:
        try:
            total = len(steps)
        except TypeError:
            total = 0
    done = 0
    try:
        # "\n" y no "\r" delante: la línea del paso (que acaba sin salto) se queda, y la consola web no
        # muestra líneas vacías si ya estábamos al principio de una.
        print("\n" + _line(0, total, what), end="", flush=True)
        for item in steps:
            yield item
            done += 1
            print("\r" + _line(done, total, what), end="", flush=True)
    finally:
        print(flush=True)
        _label = (0, 1)


_open = [False]


def update(done, total):
    """
    The same line, for a sampler that reports its own progress (a progress(done, total) callback).
    It ends the line by itself when done reaches total.
    La misma línea, para un muestreador que avisa él mismo (callback progress(done, total)).
    """
    global _label
    print(("\r" if _open[0] else "\n") + _line(done, total), end="", flush=True)
    _open[0] = done < total
    if not _open[0]:
        print(flush=True)
        _label = (0, 1)


def _clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


class Timer:
    """
    Average time of a round of previews, to add the rounds still to come to the ETA.
    It needs no hook around the previews: eta() is called once per step, and the time between two
    calls that is not the training step itself went to what came after the previous step. When that
    step made previews, that is a round of previews (with a checkpoint save if both fell together).
    Tiempo medio de una ronda de previews. No hace falta envolver las previews: eta() se llama una vez
    por paso, y el tiempo entre dos llamadas que no es el propio paso fue a lo que vino tras el anterior.
    """

    def __init__(self):
        self.total = 0.0
        self.rounds = 0
        self._last = None       # (time, step) of the previous call

    def eta(self, train_seconds, step_seconds, step, total_steps, preview_every):
        """"HH:MM:SS", plus the previews left (" (incl. previews)") once one round has been timed."""
        now = time.time()
        if self._last is not None:
            before, last_step = self._last
            if preview_every and preview_every > 0 and last_step % preview_every == 0 and step == last_step + 1:
                self.total += max(0.0, now - before - step_seconds)
                self.rounds += 1
        self._last = (now, step)
        left = 0
        if self.rounds and preview_every and preview_every > 0 and total_steps > step:
            left = total_steps // preview_every - step // preview_every
        if left <= 0:
            return _clock(train_seconds)
        from i18n import t
        return _clock(train_seconds + left * self.total / self.rounds) + " " + t("(incl. previews)")
