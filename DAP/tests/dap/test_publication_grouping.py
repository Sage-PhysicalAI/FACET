"""Publication groups support large selections without recursive traversal."""
from dap.execution.grouping import publication_groups


def test_many_episodes_sharing_a_file_form_one_group() -> None:
    """Large shared shards retain every episode and camera without recursion."""
    tasks = [
        {'unit_id': f'{episode}-{camera}', 'camera': camera,
         'episodes': [{'episode_index': episode, 'data_spans': [{'path': 'data/shared.parquet'}],
                       'videos': {camera: [{'path': f'videos/{camera}/{episode}.mp4'}]}}]}
        for episode in range(2000) for camera in ['head', 'wrist']
    ]
    assert publication_groups(tasks) == [[task['unit_id'] for task in tasks]]
