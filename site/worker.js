// Runs the solver off the page's own thread, so nothing freezes while it works.
// solver/ holds a copy of cpp/build-web. The script is called .js there, because some web servers send .mjs as plain text.
let solver;

self.onmessage = async ({ data: problem }) => {
  try {
    solver ??= await (await import('./solver/solver.js')).default();
    const began = performance.now(), answer = JSON.parse(solver.solve(JSON.stringify(problem)));
    self.postMessage(answer.error ? { trouble: answer.error } : { answer, seconds: (performance.now() - began) / 1000 });
  } catch (why) {
    self.postMessage({ trouble: String(why) });
  }
};
