import os
from html import escape

import requests


class EmailSender:
    def __init__(self):
        self.url = os.environ["AMR_MAIL_URL"]
        self.headers = {
            "Authorization": f"Bearer {os.environ['AMR_MAIL_TOKEN']}",
            "Content-Type": "application/x-www-form-urlencoded",
        }

    def send_email(self, recipients, subject, message_content):
        data = {
            "recipients": ",".join(recipients),
            "subject": subject,
            "messageContent": message_content,
        }
        response = requests.post(self.url, headers=self.headers, data=data, timeout=15)
        response.raise_for_status()
        return response.text

    @staticmethod
    def build_table_html(table):
        rows = []
        for row in table:
            cells = "".join(f"<td>{escape(str(cell))}</td>" for cell in row)
            rows.append(f"<tr>{cells}</tr>")
        return "<table>" + "".join(rows) + "</table>"

    @staticmethod
    def build_html_content(table_html):
        return f"<html><body>{table_html}</body></html>"
