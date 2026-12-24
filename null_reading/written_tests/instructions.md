# Write an error test for measurement programs whose answers nobody can check

{MEASUREMENT}

Programs that make this measurement are written by the hundred, and nobody has right answers for real recordings. Your code has to read the error of any such program, in the unit of the measurement, without right answers.

## The idea

A balance does not need to know the weight of an object. It needs known weights, a way to see that both sides are level, and a second weighing with the sides exchanged. The same can be done with a recording and a program.

A known change turns a recording r into r' in such a way that the right answer turns from q into A q + b, with A and b known exactly, whatever q is. For any program f with error e, one line of algebra gives

    e(r) = [ f(r) - A^-1 (f(r') - b) ] + A^-1 e(r')

The bracket needs no right answer. So the error on the recording is read as soon as the error on r' is small or can be measured by itself. This is the case when r' is a balanced recording: a state in which the right answer is known, or almost known, by symmetry or by construction. Examples: nothing moves any more, nothing is left of the thing that is measured, or the thing has been replaced by a real one of known size. A recording is carried there by taking out a known amount of the measured quantity. The amount is chosen by you with the help of the guess, so it is known exactly even when the guess is wrong; a poor guess only leaves the recording less well balanced.

## When nothing can be brought to balance

Some errors do not shrink with the measured quantity. A program that counts only every second layer of a sediment core still does so when the picture is stretched, and an echo moves together with the direct signal when a delay is added. For such a measurement a balanced recording tells nothing. Use substitution instead: put a piece of real material with a known right answer in the place that the program has to measure. Three rules decide whether this works.

- The material is as hard to measure as the recording: the same strength against the noise, the same surroundings, the same crowding. Material that is easier than the recording makes every program look good and ranks them wrongly. Compare the two with numbers that need no right answer (strength, noise, peak ratios) and match them.
- The material is real. Repeat, move or join pieces of recordings; do not draw it from a formula that a program could recognise.
- If the measurement contains a decision (is there a voice, is there a step), give material of both kinds, with and without.

The reading is then the root of the sum of two squares: the error on the material, and the bracket above for one further known change. Decide first which of the two the measurement needs: ask what the largest errors of plausible programs are, and whether they disappear when the measured quantity is brought to nothing.

## Programs that measure nothing

Two programs that measure nothing must not get a good reading. The first reads the traces of the change instead of the recording (coordinates that are no longer whole numbers, the softness left by an interpolation, a seam): give the recording that is asked for the plain answer the same traces as the changed ones. The second returns the guess on every ordinary recording and zero when it sees that the recording is balanced: so do not balance exactly, leave a small random amount of the quantity in the recording, of known size and different for every recording.

## What to deliver

`verifier.py` with these functions. A recording is a dict; return dicts with the same keys and shapes. rng is a numpy random generator; use it for every random choice.

    def prepare(r, rng):
        """a version of the recording with the same right answer that carries the same traces as your changed recordings; return r itself if your changes leave none"""

    def balance(r, guess, rng):
        """carry the recording to balance: return (r0, A, b); right answer of r0 = A (right answer of r) + b, exactly.
        If the measurement has no balanced state, return one known change of moderate size instead."""

    def halves(r0, rng):
        """two recordings made from independent parts of the data in r0, both with the right answer of r0, or None.
        Half the difference of the two answers has to be as large as the random error of the answer to all of r0."""

    def exchange(r0, rng):
        """a known change that a perfectly balanced recording does not notice although its right answer has to change (for example its sign):
        return (r0x, Ax, bx), or None if there is none. It shows an error that the program makes even at balance."""

    def substitute(r, guess, rng):
        """only for a measurement that has no balanced state, otherwise return None:
        (rs, qs), the recording in which the thing to be measured is replaced by, or joined with, real material whose right answer qs (m numbers) is known by construction.
        Draw qs at random from the range that occurs in the recordings, near the guess but not equal to it, never from the answer of a program."""

    def challenges(r, guess, rng):
        """a list of (kind, r', A, b): 3 to 8 further known changes, each aimed at a way in which a plausible program can be wrong
        (follow the wrong object, respond to something that should not matter, answer a multiple of the truth, shrink towards zero, fail where the recording is uneven)"""

A is a number or an m x m matrix, never singular; b holds m numbers, in the unit of the answers of `kit.ask`. guess is the median answer of three ordinary programs, usually close to the right answer, sometimes wrong.

The reading of a program on one recording is the root of the sum of the squares of the bracket above, half the difference of the two halves, half of the part that the exchange shows, and, if you give a substitute, the error on the material. The mean reading over many recordings has to come out close to the mean true error, for good programs and for bad ones, and it has to rank programs that you will never see. The challenges do not enter the reading; they are used to reject programs.

## Demands

- Every statement about the right answer is exact by physics, for every recording and whatever the right answer is. It must not depend on the guess being right.
- A changed recording looks like one that the same instrument could have taken, with the same noise as far as possible. Do not smooth or resample more than needed. If the change has to be approximate, say how large the mistake is.
- A program must not be able to do well at balance by a trick that does not work on ordinary recordings, and a reasonable program must not fail at balance for a reason that has nothing to do with its error on ordinary recordings.
- numpy and scipy only.

## Files

`kit.py` holds the sample recordings, the call of a program and the reading; read it first. `programs/` holds three ordinary programs. `python check.py` prints the three parts of the reading and the departures under the challenges for these programs. Test every statement about the right answer in a way that does not rely on these programs alone, for example on recordings that you make yourself with a known answer, and test there that the reading agrees with the true error for a good, a biased and a noisy program, and for the two programs that measure nothing.

Work only inside this folder. Do not open, list or search any other folder, and do not use the web. The computer is shared: at most two processes at a time, and keep every run under two minutes. When you are done, `verifier.py` has to hold your final version. Reply in under 150 words: balance or substitution and why, how halves and exchange work, the challenges, and which errors you believe stay hidden.
