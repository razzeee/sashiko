CREATE TABLE IF NOT EXISTS superseded_forge_reviews (
    patchset_id INTEGER PRIMARY KEY REFERENCES patchsets(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS forge_review_generations (
    patchset_id INTEGER PRIMARY KEY REFERENCES patchsets(id) ON DELETE CASCADE,
    generation INTEGER NOT NULL
);
