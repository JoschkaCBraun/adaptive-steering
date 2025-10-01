"""Count ArXiv articles with token lengths between 4k and 5k."""

import pandas as pd
from pathlib import Path

def count_articles_4k_5k():
    """Count articles with token lengths between 4000 and 5000."""
    # Load the parquet file
    data_path = Path("datasets/arXiv/arxiv_4k8k_abstract150_300.parquet")
    
    print(f"Loading data from {data_path}...")
    df = pd.read_parquet(data_path)
    
    # Get total number of articles
    total_articles = len(df)
    print(f"Total articles in dataset: {total_articles}")
    
    # Count articles between 4k and 5k tokens
    articles_4k_5k = df[(df['token_count'] >= 4000) & (df['token_count'] < 5000)]
    count_4k_5k = len(articles_4k_5k)
    
    # Calculate percentage
    percentage = (count_4k_5k / total_articles) * 100
    
    print(f"\nArticles with 4k-5k tokens: {count_4k_5k}")
    print(f"Percentage of total: {percentage:.2f}%")
    
    # Show distribution statistics
    print(f"\nToken count statistics for 4k-5k articles:")
    print(f"Mean: {articles_4k_5k['token_count'].mean():.2f}")
    print(f"Std: {articles_4k_5k['token_count'].std():.2f}")
    print(f"Min: {articles_4k_5k['token_count'].min()}")
    print(f"Max: {articles_4k_5k['token_count'].max()}")
    
    # Show overall distribution
    print(f"\nOverall token count distribution:")
    print(f"Mean: {df['token_count'].mean():.2f}")
    print(f"Std: {df['token_count'].std():.2f}")
    print(f"Min: {df['token_count'].min()}")
    print(f"Max: {df['token_count'].max()}")
    
    # Show quartiles
    print(f"\nToken count quartiles:")
    for q in [0.25, 0.5, 0.75]:
        print(f"{int(q*100)}th percentile: {df['token_count'].quantile(q):.0f}")

if __name__ == "__main__":
    count_articles_4k_5k()