function bindQuizzes() {
  document.querySelectorAll(".quiz:not([data-quiz-bound])").forEach((quiz) => {
    quiz.dataset.quizBound = "true";
    const button = quiz.querySelector(".quiz-check");
    const result = quiz.querySelector(".quiz-result");
    button.addEventListener("click", () => {
      const answer = quiz.querySelector("input:checked");
      quiz.querySelector(".quiz-correct")?.classList.remove("quiz-correct");
      if (!answer) {
        result.textContent = "Choose an answer first.";
        return;
      }
      const correct = answer.hasAttribute("data-correct");
      answer.closest("label").classList.toggle("quiz-correct", correct);
      result.textContent = correct ? `✓ Correct. ${button.dataset.explanation}` : "Try again.";
    });
  });
}

if (typeof document$ === "undefined") bindQuizzes();
else document$.subscribe(bindQuizzes);
