// What a threshold means at two hospitals. Copyright (c) 2026 Mohammed Aflah. MIT Licence.

const sum = (list) => list.reduce((total, v) => total + v, 0);

/** How many scores lie at or above a step, and how many there are. */
export const flagged = (counts, step) => ({ count: sum(counts.slice(step)), total: sum(counts) });

/** One hospital at one threshold. `common` is the share of X-rays that show pneumonia. */
export function weigh({ sick, well }, step, common) {
  const caught = flagged(sick, step),
    alarms = flagged(well, step),
    found = caught.count / caught.total,
    false_alarm = alarms.count / alarms.total,
    right = found * common,
    wrong = false_alarm * (1 - common);
  return { caught, alarms, found, false_alarm, believed: right + wrong ? right / (right + wrong) : null };
}

/** The points of the curve: false alarms against cases caught, from the strictest threshold to the loosest. */
export const curve = (hospital) =>
  Array.from({ length: hospital.sick.length + 1 }, (_, i) => {
    const { found, false_alarm } = weigh(hospital, hospital.sick.length - i, 0.5);
    return [false_alarm, found];
  });
