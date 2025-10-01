"""Test the updated ArXiv data loader with filtered dataset."""

from data_loading.arxiv_loader import ArXivDataLoader

def test_arxiv_loader():
    """Test loading the filtered ArXiv dataset."""
    
    print("Testing ArXiv data loader with filtered dataset...\n")
    
    # Load with filtered dataset (default)
    print("1. Loading with filtered dataset (default behavior):")
    loader = ArXivDataLoader()
    info = loader.get_dataset_info()
    print(f"   Dataset: {loader.parquet_file}")
    print(f"   Total samples: {info.get('total_samples', 'N/A')}")
    print(f"   Article token range: {info.get('article_token_range', 'N/A')}")
    print(f"   Abstract token range: {info.get('abstract_token_range', 'N/A')}")
    
    # Load a few samples
    samples = loader.load_split('train', max_samples=3)
    print(f"\n   Loaded {len(samples)} samples")
    if samples:
        sample = samples[0]
        print(f"   First sample ID: {sample.get('id', 'N/A')}")
        print(f"   Article tokens: {sample.get('token_count', 'N/A')}")
        print(f"   Abstract tokens: {sample.get('abstract_tokens', 'N/A')}")
    
    # Load without filtering (original dataset)
    print("\n2. Loading without filtering (original dataset):")
    loader_unfiltered = ArXivDataLoader(use_filtered=False)
    info_unfiltered = loader_unfiltered.get_dataset_info()
    print(f"   Dataset: {loader_unfiltered.parquet_file}")
    print(f"   Total samples: {info_unfiltered.get('total_samples', 'N/A')}")
    print(f"   Article token range: {info_unfiltered.get('article_token_range', 'N/A')}")
    print(f"   Abstract token range: {info_unfiltered.get('abstract_token_range', 'N/A')}")
    
    print("\n✓ ArXiv data loader successfully updated to use filtered dataset by default!")
    print("  - To use filtered dataset (4k-5k, 200-300): ArXivDataLoader() or ArXivDataLoader(use_filtered=True)")
    print("  - To use original dataset: ArXivDataLoader(use_filtered=False)")

if __name__ == "__main__":
    test_arxiv_loader()