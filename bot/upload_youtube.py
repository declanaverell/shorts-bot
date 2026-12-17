"""Uploads to your own YouTube channel through the official API, spaced through the day.

Only runs when the repo secret YT_UPLOAD is "1". Leave it off until Google has approved
(audited) your API project: before that, YouTube locks API uploads to private."""
import datetime as dt
import os

CATEGORY = {"facts": "27", "whatif": "28", "pov": "24", "loop": "24"}  # Education, Sci&Tech, Entertainment


def _client():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        None, refresh_token=os.environ["YT_REFRESH_TOKEN"], token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_CLIENT_ID"], client_secret=os.environ["YT_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"])
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_all(items, first_hour_utc=11, gap_hours=2):
    from googleapiclient.http import MediaFileUpload

    yt = _client()
    day = dt.datetime.now(dt.timezone.utc).replace(hour=first_hour_utc, minute=0, second=0, microsecond=0)
    if day < dt.datetime.now(dt.timezone.utc):
        day += dt.timedelta(hours=1)
    for i, (path, m) in enumerate(items):
        when = day + dt.timedelta(hours=gap_hours * i)
        tags = [t.lstrip("#") for t in m.get("hashtags", [])]
        body = {
            "snippet": {"title": m["title"][:100],
                        "description": f"{m.get('description', '')}\n\n{' '.join(m.get('hashtags', []))}"[:4900],
                        "tags": tags[:15], "categoryId": CATEGORY.get(m["format"], "24")},
            "status": {"privacyStatus": "private", "publishAt": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True},
        }
        req = yt.videos().insert(part="snippet,status", body=body,
                                 media_body=MediaFileUpload(str(path), mimetype="video/mp4", resumable=True))
        resp = None
        while resp is None:
            _, resp = req.next_chunk()
        print(f"uploaded {path.name} -> https://youtu.be/{resp['id']} (goes public {when:%H:%M} UTC)")
