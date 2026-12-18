"""Evaluation cases. Ground truth = a reference DuckDB query (written independently of the LLM).

Tables: `sales` (sample_sales.csv) and `targets` (sample_targets.csv).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    difficulty: str  # easy | medium | hard
    question: str
    sql: str


_Q = "strftime(order_date, '%Y-%m')"

CASES: list[Case] = [
    # ---- easy: one aggregate / one grouping ------------------------------------------------
    Case("E01", "easy", "What is the total revenue?", "SELECT ROUND(SUM(revenue),2) AS total_revenue FROM sales"),
    Case("E02", "easy", "What is the total profit?", "SELECT ROUND(SUM(profit),2) AS total_profit FROM sales"),
    Case("E03", "easy", "How many orders are there?", "SELECT COUNT(*) AS orders FROM sales"),
    Case("E04", "easy", "What is the average revenue per order?", "SELECT ROUND(AVG(revenue),2) AS avg_revenue FROM sales"),
    Case("E05", "easy", "Show total revenue by region", "SELECT region, ROUND(SUM(revenue),2) AS revenue FROM sales GROUP BY region"),
    Case("E06", "easy", "Show total profit by product category", "SELECT category, ROUND(SUM(profit),2) AS profit FROM sales GROUP BY category"),
    Case("E07", "easy", "How many orders came from each sales channel?", "SELECT sales_channel, COUNT(*) AS orders FROM sales GROUP BY sales_channel"),
    Case("E08", "easy", "What is the average discount by product category?", "SELECT category, ROUND(AVG(discount),4) AS avg_discount FROM sales GROUP BY category"),
    Case("E09", "easy", "What are the top 5 products by total revenue?", "SELECT product, ROUND(SUM(revenue),2) AS revenue FROM sales GROUP BY product ORDER BY revenue DESC LIMIT 5"),
    Case("E10", "easy", "Total quantity sold per customer segment", "SELECT customer_segment, SUM(quantity) AS units FROM sales GROUP BY customer_segment"),
    # ---- medium: time, filters, ratios, multi-dimension -----------------------------------
    Case("M01", "medium", "Show the monthly revenue trend", f"SELECT {_Q} AS month, ROUND(SUM(revenue),2) AS revenue FROM sales GROUP BY 1 ORDER BY 1"),
    Case("M02", "medium", "Compare revenue and profit by year", "SELECT year(order_date) AS year, ROUND(SUM(revenue),2) AS revenue, ROUND(SUM(profit),2) AS profit FROM sales GROUP BY 1 ORDER BY 1"),
    Case("M03", "medium", "What is the profit margin percentage by category?", "SELECT category, ROUND(SUM(profit)*100.0/SUM(revenue),2) AS margin_pct FROM sales GROUP BY category"),
    Case("M04", "medium", "Show revenue by region and sales channel", "SELECT region, sales_channel, ROUND(SUM(revenue),2) AS revenue FROM sales GROUP BY region, sales_channel"),
    Case("M05", "medium", "Revenue by customer segment in 2025 only", "SELECT customer_segment, ROUND(SUM(revenue),2) AS revenue FROM sales WHERE year(order_date)=2025 GROUP BY customer_segment"),
    Case("M06", "medium", "Top 5 countries by average order value", "SELECT country, ROUND(AVG(revenue),2) AS avg_order_value FROM sales GROUP BY country ORDER BY avg_order_value DESC LIMIT 5"),
    Case("M07", "medium", "Which products have an average discount above 7%?", "SELECT product, ROUND(AVG(discount),4) AS avg_discount FROM sales GROUP BY product HAVING AVG(discount) > 0.07"),
    Case("M08", "medium", "What is the total revenue from orders with quantity of 5 or more?", "SELECT ROUND(SUM(revenue),2) AS revenue FROM sales WHERE quantity >= 5"),
    Case("M09", "medium", "What share of total revenue does each sales channel contribute, in percent?", "SELECT sales_channel, ROUND(SUM(revenue)*100.0/(SELECT SUM(revenue) FROM sales),2) AS share_pct FROM sales GROUP BY sales_channel"),
    Case("M10", "medium", "Average profit per order by region", "SELECT region, ROUND(AVG(profit),2) AS avg_profit FROM sales GROUP BY region"),
    Case("M11", "medium", "How many distinct products were sold in each category?", "SELECT category, COUNT(DISTINCT product) AS products FROM sales GROUP BY category"),
    Case("M12", "medium", "Which quarter had the highest total revenue?", "SELECT year(order_date) AS year, quarter(order_date) AS quarter, ROUND(SUM(revenue),2) AS revenue FROM sales GROUP BY 1,2 ORDER BY revenue DESC LIMIT 1"),
    # ---- hard: joins, window functions, comparisons ---------------------------------------
    Case("H01", "hard", "Compare 2025 revenue to the revenue target for each region and give attainment percent",
         "SELECT s.region, ROUND(s.revenue,2) AS revenue, ROUND(t.target,2) AS target, ROUND(s.revenue*100.0/t.target,2) AS attainment_pct "
         "FROM (SELECT region, SUM(revenue) AS revenue FROM sales WHERE year(order_date)=2025 GROUP BY region) s "
         "JOIN (SELECT region, SUM(revenue_target) AS target FROM targets WHERE year=2025 GROUP BY region) t USING(region)"),
    Case("H02", "hard", "Which region and category combinations beat their 2025 revenue target?",
         "SELECT s.region, s.category, ROUND(s.revenue,2) AS revenue, t.revenue_target AS target "
         "FROM (SELECT region, category, SUM(revenue) AS revenue FROM sales WHERE year(order_date)=2025 GROUP BY 1,2) s "
         "JOIN targets t ON t.region=s.region AND t.category=s.category AND t.year=2025 WHERE s.revenue > t.revenue_target"),
    Case("H03", "hard", "Show month-over-month revenue growth percent",
         f"SELECT month, ROUND(revenue,2) AS revenue, ROUND((revenue-LAG(revenue) OVER (ORDER BY month))*100.0/LAG(revenue) OVER (ORDER BY month),2) AS growth_pct "
         f"FROM (SELECT {_Q} AS month, SUM(revenue) AS revenue FROM sales GROUP BY 1) ORDER BY month"),
    Case("H04", "hard", "What is the most profitable product in each category?",
         "SELECT category, product, ROUND(profit,2) AS profit FROM (SELECT category, product, SUM(profit) AS profit, "
         "ROW_NUMBER() OVER (PARTITION BY category ORDER BY SUM(profit) DESC) AS rn FROM sales GROUP BY 1,2) WHERE rn=1"),
    Case("H05", "hard", "Show cumulative revenue by month",
         f"SELECT month, ROUND(SUM(revenue) OVER (ORDER BY month),2) AS cumulative_revenue FROM (SELECT {_Q} AS month, SUM(revenue) AS revenue FROM sales GROUP BY 1) ORDER BY month"),
    Case("H06", "hard", "What percent of total profit do the top 3 countries generate each?",
         "SELECT country, ROUND(SUM(profit)*100.0/(SELECT SUM(profit) FROM sales),2) AS profit_share_pct FROM sales GROUP BY country ORDER BY SUM(profit) DESC LIMIT 3"),
    Case("H07", "hard", "Year-over-year revenue growth percent by category from 2024 to 2025",
         "SELECT category, ROUND((SUM(revenue) FILTER (WHERE year(order_date)=2025) - SUM(revenue) FILTER (WHERE year(order_date)=2024))*100.0/SUM(revenue) FILTER (WHERE year(order_date)=2024),2) AS yoy_growth_pct FROM sales GROUP BY category"),
    Case("H08", "hard", "Which customer segment has the highest profit margin, and what is it?",
         "SELECT customer_segment, ROUND(SUM(profit)*100.0/SUM(revenue),2) AS margin_pct FROM sales GROUP BY 1 ORDER BY margin_pct DESC LIMIT 1"),
]
