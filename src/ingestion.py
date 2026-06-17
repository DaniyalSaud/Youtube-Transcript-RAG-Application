from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id_from_url(url: str) -> str:
    parsed_url = urlparse(url)

    if parsed_url.netloc in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
        query_params = parse_qs(parsed_url.query)
        video_ids = query_params.get("v")
        if video_ids and video_ids[0]:
            return video_ids[0]

        if parsed_url.path.startswith("/shorts/"):
            return parsed_url.path.split("/shorts/")[-1].split("/")[0]

    if parsed_url.netloc in {"youtu.be", "www.youtu.be"}:
        return parsed_url.path.lstrip("/").split("/")[0]

    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]

    raise ValueError("Invalid YouTube URL format")


def get_transcript(video_id: str):
    ytt_api = YouTubeTranscriptApi()
    fetched_transcript = ytt_api.fetch(video_id)

    transcript = ""

    for snippet in fetched_transcript:
        transcript += snippet.text + " "

    return transcript, fetched_transcript.video_id


if __name__ == "__main__":
    test_url = "https://www.youtube.com/watch?v=JAPMSoM6U7w"

    video_id = extract_video_id_from_url(test_url)

    (transcript, video_id) = get_transcript(video_id)

    print(f"Sample : {transcript[:500]}")
