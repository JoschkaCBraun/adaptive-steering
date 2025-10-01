"""Filter ArXiv articles with 4k-5k tokens and 200-300 abstract tokens."""

import pandas as pd
from pathlib import Path

def filter_articles():
    """Filter articles with specific token constraints."""
    # Load the parquet file
    data_path = Path("datasets/arXiv/arxiv_4k8k_abstract150_300.parquet")
    
    print(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    
    # Get total number of articles
    total_articles = len(df)
    print(f"Total articles in dataset: {total_articles}")
    
    # Filter by article length (4k-5k tokens)
    articles_4k_5k = df[(df['token_count'] >= 4000) & (df['token_count'] <= 5000)]
    print(f"\nArticles with 4k-5k tokens: {len(articles_4k_5k)} ({len(articles_4k_5k)/total_articles*100:.2f}%)")
    
    # Further filter by abstract length (200-300 tokens)
    filtered_articles = articles_4k_5k[
        (articles_4k_5k['abstract_tokens'] >= 200) & 
        (articles_4k_5k['abstract_tokens'] <= 300)
    ]
    
    count_filtered = len(filtered_articles)
    print(f"\nArticles with BOTH constraints:")
    print(f"  - 4k-5k article tokens")
    print(f"  - 200-300 abstract tokens")
    print(f"Count: {count_filtered} ({count_filtered/total_articles*100:.2f}% of total)")
    
    # Show statistics for filtered set
    if count_filtered > 0:
        print(f"\nFiltered dataset statistics:")
        print(f"Article tokens - Mean: {filtered_articles['token_count'].mean():.2f}, Std: {filtered_articles['token_count'].std():.2f}")
        print(f"Abstract tokens - Mean: {filtered_articles['abstract_tokens'].mean():.2f}, Std: {filtered_articles['abstract_tokens'].std():.2f}")
        
        # Save the filtered dataset
        output_path = Path("datasets/arXiv/arxiv_4k5k_abstract200_300.parquet")
        filtered_articles.to_parquet(output_path, index=False)
        print(f"\nFiltered dataset saved to: {output_path}")
        
        # Also save metadata
        metadata = {
            "total_samples": count_filtered,
            "article_token_range": "4k-5k",
            "abstract_token_range": "200-300",
            "fields": list(filtered_articles.columns),
            "source_file": str(data_path),
            "statistics": {
                "avg_article_tokens": float(filtered_articles['token_count'].mean()),
                "std_article_tokens": float(filtered_articles['token_count'].std()),
                "avg_abstract_tokens": float(filtered_articles['abstract_tokens'].mean()),
                "std_abstract_tokens": float(filtered_articles['abstract_tokens'].std())
            }
        }
        
        import json
        metadata_path = Path("datasets/arXiv/arxiv_4k5k_abstract200_300_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to: {metadata_path}")
        
        # Show a few examples
        print(f"\nExample articles:")
        for i, (idx, row) in enumerate(filtered_articles.head(3).iterrows()):
            print(f"\n--- Example {i+1} (ID: {row['id']}) ---")
            print(f"Article tokens: {row['token_count']}")
            print(f"Abstract tokens: {row['abstract_tokens']}")
            print(f"Abstract preview: {row['abstract'][:150]}...")

if __name__ == "__main__":
    filter_articles()