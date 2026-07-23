-- Payment-Integrity candidate detection in SQL (Databricks / Spark SQL dialect).
-- These rule-based queries pre-filter the claim volume the ML model and agent
-- then score — the standard two-stage PI funnel (cheap SQL rules -> expensive AI).

-- 1. Duplicate suspects: same member + provider + code set within 7 days
WITH keyed AS (
  SELECT claim_id, member_id, provider_id, codes, service_date, paid_amount,
         LAG(service_date) OVER (
           PARTITION BY member_id, provider_id, codes ORDER BY service_date
         ) AS prev_service_date
  FROM claims
)
SELECT claim_id, member_id, provider_id, codes, paid_amount,
       DATEDIFF(service_date, prev_service_date) AS days_since_prior
FROM keyed
WHERE prev_service_date IS NOT NULL
  AND DATEDIFF(service_date, prev_service_date) <= 7;

-- 2. Unbundling suspects: components billed without the bundle
SELECT claim_id, provider_id, codes, paid_amount
FROM claims
WHERE codes LIKE '%P6001%' AND codes LIKE '%P6002%'
  AND codes NOT LIKE '%P6000%';

-- 3. Provider upcoding profile: share of top-level E/M (P1004) per provider,
--    flagged when it exceeds the 30% peer threshold (PI-EM policy)
SELECT provider_id,
       COUNT(*)                                                       AS em_claims,
       SUM(CASE WHEN codes LIKE '%P1004%' THEN 1 ELSE 0 END)          AS top_em,
       ROUND(100.0 * SUM(CASE WHEN codes LIKE '%P1004%' THEN 1 ELSE 0 END)
             / COUNT(*), 1)                                            AS top_em_pct
FROM claims
WHERE codes LIKE '%P100%'
GROUP BY provider_id
HAVING top_em_pct > 30
ORDER BY top_em_pct DESC;

-- 4. Feed for the ML model: one row per claim with rule flags materialized
SELECT claim_id, member_id, provider_id, n_codes, paid_amount,
       CASE WHEN codes LIKE '%P1004%' THEN 1 ELSE 0 END AS has_top_em,
       CASE WHEN codes LIKE '%P6001%' AND codes LIKE '%P6002%'
                 AND codes NOT LIKE '%P6000%' THEN 1 ELSE 0 END AS unbundled
FROM claims;
