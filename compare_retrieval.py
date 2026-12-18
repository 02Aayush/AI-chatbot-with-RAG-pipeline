"""Compare naive vs advanced retrieval side by side. No LLM, so no API cost.
Run with:  python compare_retrieval.py "your question" """
import sys
import time

from rag_core import load_vectorstore, build_retriever, format_sources

QUESTIONS = sys.argv[1:] or [
    "What are the symptoms of diabetes?",
    "What is the treatment for Tay-Sachs disease?",
    "Side effects of acetaminophen overdose",
]


def main():
    vectorstore = load_vectorstore()
    retrievers = {mode: build_retriever(vectorstore, mode) for mode in ("naive", "advanced")}

    for question in QUESTIONS:
        print("\n" + "=" * 80 + f"\nQ: {question}")
        for mode, retriever in retrievers.items():
            start = time.perf_counter()
            docs = retriever.invoke(question)
            took = time.perf_counter() - start
            print(f"\n  [{mode}]  ({took:.2f}s)")
            for s in format_sources(docs):
                print(f"    p. {s['page']:>4} | {s['snippet'][:100]}")


if __name__ == "__main__":
    main()
