-- Must be 0. A cite with a pipe that is neither |seed: nor |arc: would be counted as a real pick by the queries here.
SELECT count(*) FROM experience_use WHERE citing_ref LIKE '%|%' AND citing_ref NOT LIKE '%|seed:%' AND citing_ref NOT LIKE '%|arc:%'
