-- Metadata + first pass + the REVIEWED statements (table `reviewed`, the final dataset), one row
-- per statement, for reviewing the results against
-- the theory (Cristiano & Monsees: object conduct/control, scope Telegram only/all platforms).
--
-- Every first-pass relevant article appears: with one row per statement, or with one row
-- (statement_no 0, second_pass_relevant 0, exclusion_justification filled) when the second
-- pass found no statement, or with empty second-pass columns when it has not run yet.
--
--   sqlite3 -header -csv data/telegram.db < export_annotations.sql > annotations.csv

SELECT
    s.id                                   AS id,             -- row of `reviewed`: the "id N" cited in the essay
    p.id                                   AS publication_id,
    p.source,
    p.external_id                          AS article_id,
    substr(p.published, 1, 10)             AS published,
    strftime('%Y', p.published)            AS year,
    p.url,
    p.headline,
    (SELECT group_concat(value, '; ') FROM json_each(p.authors))        AS authors,
    (SELECT group_concat(value, '; ') FROM json_each(p.search_queries)) AS search_queries,
    length(p.text)                         AS text_chars,
    -- first pass
    f.confidence                           AS fp_confidence,
    f.evidence                             AS fp_evidence,
    f.justification                        AS fp_justification,
    -- second pass, article level
    s.is_relevant                          AS second_pass_relevant,
    s.exclusion_justification,
    -- second pass, statement
    s.statement_no,
    s.speaker_name,
    s.organisation,
    s.actor_type,
    s.measure,
    s.stance,
    s.object,
    s.scope,
    s.frame,
    s.argument,
    s.quote_uk,
    s.confidence                           AS sp_confidence,
    f.model                                AS fp_model,
    s.model                                AS sp_model
FROM publication p
JOIN first_pass_annotation f
    ON f.publication_id = p.id AND f.project = 'telegram' AND f.is_relevant = 1
LEFT JOIN reviewed s
    ON s.publication_id = p.id AND s.project = 'telegram'
ORDER BY p.published, s.statement_no;
