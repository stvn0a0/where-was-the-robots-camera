// What a page calls: solver.solve(text) gives the answer as text. The problem goes on the heap, because a long
// recording is several megabytes and the stack holds one.
Module['solve'] = (problem) => {
  const at = stringToNewUTF8(problem);
  try {
    return UTF8ToString(_solve(at));
  } finally {
    _free(at);
  }
};
