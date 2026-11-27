"""LangChain's own vector store tests, run against Silt: pytest adapters/langchain-silt/tests"""
import tempfile

import pytest
from langchain_tests.integration_tests import VectorStoreIntegrationTests

from langchain_silt import SiltVectorStore


class TestSiltStandard(VectorStoreIntegrationTests):
    @pytest.fixture()
    def vectorstore(self):
        vs = SiltVectorStore.open(tempfile.mkdtemp() + "/s", self.get_embeddings())
        yield vs
        vs.close()
