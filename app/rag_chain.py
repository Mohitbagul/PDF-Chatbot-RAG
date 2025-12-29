###################################### FOR HUGGING FACE MODEL (ACTIVE)

from app.hf_llm import query_hf_api


class RAGChain:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore

    def run(self, user_query: str) -> str:
        """
        1. Retrieve relevant chunks from vectorstore
        2. Build context strictly from uploaded PDF
        3. Send question + context to Hugging Face LLM
        """

        # Retrieve similar chunks
        docs = self.vectorstore.similarity_search(user_query, k=4)

        if not docs:
            return (
                "The uploaded document does not contain information "
                "to answer this question."
            )

        # Build context ONLY from PDF
        context = "\n\n".join(doc.page_content for doc in docs)

        # Send to Hugging Face LLM
        return query_hf_api(
            question=user_query,
            context=context
        )


# ###################################### FOR GEMINI API (COMMENTED)
#
# from app.gemini_llm import query_gemini
#
#
# class RAGChain:
#     def __init__(self, vectorstore):
#         self.vectorstore = vectorstore
#
#     def run(self, user_query: str) -> str:
#         """
#         1. Retrieve relevant chunks
#         2. Build context from PDF
#         3. Send question + context to Gemini
#         """
#
#         docs = self.vectorstore.similarity_search(user_query, k=4)
#
#         if not docs:
#             return (
#                 "The uploaded document does not contain information "
#                 "to answer this question."
#             )
#
#         context = "\n\n".join(doc.page_content for doc in docs)
#
#         return query_gemini(
#             question=user_query,
#             context=context
#         )
