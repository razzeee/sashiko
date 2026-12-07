# Local static review for GNOME

Select `--project gnome` when reviewing a commit or range in a GNOME
checkout. The checkout supplies the source and Git history. GLib, GTK,
Mutter, GNOME Shell, and applications share a review profile; none of them
supplies the baseline for another repository.

Use the local review command's existing patch preparation, read-only tools,
provider configuration, and output. Select guidance by what the patch
changes. Trace ownership across language bindings when a patch changes an
introspection contract. Check Meson targets and options for a build change.
Do not require Shell-specific behavior in a GTK or GLib review.

Separate source evidence from a suggested runtime observation. For example,
when the source does not establish keyboard focus after closing an overview,
identify the comparison needed rather than claiming to have observed a
regression. Prefer a repeatable project test for that observation.

This profile is for one local checkout. It does not configure a daemon,
select a canonical clone URL for GNOME, deliver GitLab comments, or run the
code under review.
