-- First-pass relevance per year and per search query, for the Markdown report.
--
--   sqlite3 -header -markdown data/telegram.db < relevance_counts.sql

-- per year
SELECT
    strftime('%Y', p.published)                         AS year,
    count(*)                                            AS articles,
    count(f.id)                                         AS annotated,
    sum(f.is_relevant)                                  AS relevant,
    round(100.0 * sum(f.is_relevant) / count(f.id), 1)  AS pct_relevant,
    sum(f.is_relevant AND f.confidence >= 8)            AS relevant_conf_8plus
FROM publication p
LEFT JOIN first_pass_annotation f ON f.publication_id = p.id AND f.project = 'telegram'
GROUP BY year
UNION ALL
SELECT 'total', count(*), count(f.id), sum(f.is_relevant),
       round(100.0 * sum(f.is_relevant) / count(f.id), 1), sum(f.is_relevant AND f.confidence >= 8)
FROM publication p
LEFT JOIN first_pass_annotation f ON f.publication_id = p.id AND f.project = 'telegram';

-- per search query (search_queries is a JSON list; json_each also decodes escaped rows)
SELECT
    CASE WHEN EXISTS (SELECT 1 FROM json_each(p.search_queries) WHERE value = 'телеграм')
              THEN 'телеграм (incl. both)'
         WHEN EXISTS (SELECT 1 FROM json_each(p.search_queries) WHERE value = 'telegram')
              THEN 'telegram only'
         ELSE 'none' END                                AS found_by,
    count(*)                                            AS articles,
    sum(f.is_relevant)                                  AS relevant
FROM publication p
JOIN first_pass_annotation f ON f.publication_id = p.id AND f.project = 'telegram'
GROUP BY found_by;

-- relevant articles by confidence
SELECT f.confidence, count(*) AS relevant
FROM first_pass_annotation f
WHERE f.project = 'telegram' AND f.is_relevant = 1
GROUP BY f.confidence
ORDER BY f.confidence DESC;
