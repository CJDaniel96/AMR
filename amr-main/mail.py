import requests

class EmailSender:
    def __init__(self):
        self.authorization_token = 'dKHejvMjbyUGwLVMp+dvCMEMWWkQVjb1VWY4chbHoIw5Wrax5ITZLvYNZH2QeO2n6iSV9M5G8H/HwO+k0/pk7CS9ibZOmuRG++zqzgHfxYREAx0DlNQxFzTZzH5yhfyMEO6F0sz7rki93k2s/le06wdB04t89/1O/w1cDnyilFU='
        self.url = 'http://10.5.5.237:8230/message-restful/message/mail/sendPlainText'
        self.headers = {
            'Authorization': f'Bearer {self.authorization_token}',
            'Content-Type': 'application/x-www-form-urlencoded'
        }

    def send_email(self, recipients, subject, message_content):
        data = {
            'recipients': ','.join(recipients),
            'subject': subject,
            'messageContent': message_content
        }

        response = requests.post(self.url, headers=self.headers, data=data)
        return response.text

    @staticmethod
    def build_table_html(table):
        table_html = '<table>'
        for row in table:
            row_html = '<tr>'
            for cell in row:
                row_html += f'<td>{cell}</td>'
            row_html += '</tr>'
            table_html += row_html
        table_html += '</table>'
        return table_html
    
    @staticmethod
    def build_html_content(table_html):
        # 构建邮件内容
        message_content = f'''
        <html>
        <head></head>
        <body>
        <p>Here is a table:</p>
        {table_html}
        <p>Regards,<br>Your Name</p>
        </body>
        </html>
        '''
        return message_content

# 示例用法
recipients = ['richard_chiu@usiglobal.com']
subject = 'zj'

# 构建表格内容
table = [
    ['Name', 'Age', 'Country'],
    ['John Doe', '30', 'USA'],
    ['Jane Smith', '25', 'Canada'],
    ['Bob Johnson', '40', 'Australia']
]

# 调用build_table_html方法构建表格的HTML内容
table_html = EmailSender.build_table_html(table)
message_content = EmailSender.build_html_content(table_html)

email_sender = EmailSender()
response = email_sender.send_email(recipients, subject, message_content)
print(response)
