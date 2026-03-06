import os
import sys
import argparse
from dotenv import load_dotenv
from src.ingestor import DocumentIngestor
from src.qa_chain import RAGChain

load_dotenv()


def cmd_ingest(args):
    ingestor = DocumentIngestor()
    print(f"[*] Indexing: {args.pdf}")
    try:
        n = ingestor.ingest(args.pdf)
        print(f"[+] Done. {n} chunks indexed and stored.")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


def cmd_query(args):
    ingestor = DocumentIngestor()
    if not ingestor.is_ready():
        print("[ERROR] No index found. Run `ingest` first.")
        sys.exit(1)

    vs     = ingestor.get_vectorstore()
    chain  = RAGChain(vs, k=args.k)

    print(f"[*] Question: {args.question}\n")
    result = chain.query(args.question)

    print("Answer:")
    print(result["answer"])

    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  - {s['source']}  (page {s['page']})")


def cmd_clear(args):
    DocumentIngestor().clear()
    print("[+] Index cleared.")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("[ERROR] OPENAI_API_KEY is missing from environment variables.")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="RAG Document Intelligence — CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py ingest report.pdf\n"
            "  python main.py query \"What are the key risks?\"\n"
            "  python main.py clear\n"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a PDF file")
    p_ingest.add_argument("pdf", help="Path to the PDF file")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a question about indexed documents")
    p_query.add_argument("question", help="Question to ask")
    p_query.add_argument("--k", type=int, default=5, help="Chunks to retrieve (default: 5)")
    p_query.set_defaults(func=cmd_query)

    p_clear = sub.add_parser("clear", help="Delete the document index")
    p_clear.set_defaults(func=cmd_clear)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
