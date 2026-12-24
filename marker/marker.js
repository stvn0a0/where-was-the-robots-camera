// The parts of the marking page that can be tested without a browser.
// Places are in the video's own pixels, with (0, 0) at the picture's top left corner.
export const JOINTS = ['shoulder', 'elbow', 'wrist'];

export const toVideo = (p, view) => ({ x: (p.x - view.left) / view.zoom, y: (p.y - view.top) / view.zoom });
export const toScreen = (p, view) => ({ x: p.x * view.zoom + view.left, y: p.y * view.zoom + view.top });

// The final test wants ten recordings with 20 clear marks each (gate.py's `taken` is the same rule). So the page shows the
// first ten, and one spare for every finished recording that has fewer. `group` is the recording's place on the list.
const WANTED = 10, CLEAR = 20;

export function inPlay(items, marks) {
  if (items[0]?.group === undefined) return items;
  const tooFew = (group) => {
    const mine = items.filter(i => i.group === group), pictures = new Map(mine.toReversed().map(i => [i.jpg, i.id]));     // of a repeated picture, the first counts
    return mine.length > 0 && !next(mine, marks) && [...pictures.values()].flatMap(id => JOINTS.map(joint => marks[id][joint].kind)).filter(kind => kind === 'clear').length < CLEAR;
  };
  let count = WANTED;
  for (let group = 0; group < count; group++) if (tooFew(group)) count++;
  return items.filter(i => i.group < count);
}

export function next(items, marks) {
  for (const { id } of items)
    for (const joint of JOINTS)
      if (!marks[id]?.[joint]) return { id, joint };
  return null;
}

// A file saved halfway must not look like the finished one: the final test is scored only once.
export const fileName = (batch, items, marks) => `marks-${batch}${next(items, marks) ? '-unfinished' : ''}.json`;

export function back(items, now) {
  const j = JOINTS.indexOf(now.joint), i = items.findIndex(item => item.id === now.id);
  if (j > 0) return { id: now.id, joint: JOINTS[j - 1] };
  return i > 0 ? { id: items[i - 1].id, joint: JOINTS.at(-1) } : now;
}

export const exported = (items, marks) => items.flatMap(({ id }) =>
  JOINTS.filter(joint => marks[id]?.[joint]).map(joint => ({ id, joint, ...marks[id][joint] })));
